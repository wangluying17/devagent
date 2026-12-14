"""In-memory domain values; no persistence or recovery validation is provided."""

from datetime import datetime, timedelta, timezone
from enum import Enum
import json
import math
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_serializer, field_validator, model_validator


NonNegative = Annotated[int, Field(strict=True, ge=0)]
Positive = Annotated[int, Field(strict=True, gt=0)]


def _non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("Value cannot be blank")
    return value


NonBlank = Annotated[str, Field(strict=True, min_length=1), AfterValidator(_non_blank)]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _json_value(value):
    """Copy standard JSON values only; never coerce arbitrary runtime objects."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("JSON numbers must be finite")
        return value
    if type(value) is list:
        return [_json_value(item) for item in value]
    if type(value) is dict:
        if any(type(key) is not str for key in value):
            raise ValueError("JSON object keys must be strings")
        return {key: _json_value(item) for key, item in value.items()}
    raise ValueError("Only standard JSON values are permitted")


class DomainModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, validate_default=True)

    @field_validator("schema_version", mode="before", check_fields=False)
    @classmethod
    def validate_schema_version(cls, value):
        if type(value) is not int or value != 1:
            raise ValueError("Unsupported schema version")
        return value

    @field_serializer("created_at", "updated_at", "timestamp", "lease_until", check_fields=False, when_used="json")
    def serialize_timestamp(self, value):
        if value is None:
            return None
        return value.isoformat(timespec="microseconds").replace("+00:00", "Z")

    @field_validator("*", mode="after")
    @classmethod
    def validate_common_fields(cls, value):
        if isinstance(value, datetime):
            if value.tzinfo is None or value.utcoffset() != timedelta(0):
                raise ValueError("Timestamp must be timezone-aware UTC")
            return value.astimezone(timezone.utc)
        if isinstance(value, UUID) and value.int == 0:
            raise ValueError("UUID cannot be nil")
        return value

    def _validate_json_containers(self) -> None:
        # nested containers remain mutable even on frozen pydantic models
        for name in ("memory", "payload", "committed_model_responses", "pending_tools",
                     "committed_tool_results", "raw_history", "initial_evidence", "active_evidence", "round_metrics", "model_operation_ids", "tool_operation_ids", "fingerprint_manifest", "usage"):
            if name in type(self).model_fields:
                _json_value(getattr(self, name))
        # recheck container shapes after rejecting objects pydantic might coerce
        type(self).model_validate(super().model_dump(mode="python", warnings=False))

    def model_dump(self, *args, **kwargs):
        if kwargs.get("mode") == "json":
            self._validate_json_containers()
        return super().model_dump(*args, **kwargs)

    def model_dump_json(self, *args, **kwargs):
        self._validate_json_containers()
        return super().model_dump_json(*args, **kwargs)

    def to_json(self) -> str:
        """Return deterministic standard JSON; no storage or redaction is implied."""
        return json.dumps(self.model_dump(mode="json"), ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_json(cls, payload: str):
        return cls.model_validate_json(payload)

    @classmethod
    def model_validate_json(cls, json_data, **kwargs):
        # persisted recovery records must declare their own schema
        parsed = json.loads(json_data)
        if "schema_version" in cls.model_fields and (
            not isinstance(parsed, dict) or "schema_version" not in parsed
        ):
            raise ValueError("Missing schema version")
        return super().model_validate_json(json_data, **kwargs)


class RunStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    WAITING_TOOL = "WAITING_TOOL"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"


class EventType(str, Enum):
    RUN_CREATED = "RUN_CREATED"
    RUN_STARTED = "RUN_STARTED"
    MODEL_STARTED = "MODEL_STARTED"
    MODEL_FINISHED = "MODEL_FINISHED"
    MODEL_FAILED = "MODEL_FAILED"
    TOOL_STARTED = "TOOL_STARTED"
    TOOL_FINISHED = "TOOL_FINISHED"
    TOOL_FAILED = "TOOL_FAILED"
    CHECKPOINT_CREATED = "CHECKPOINT_CREATED"
    RUN_INTERRUPTED = "RUN_INTERRUPTED"
    RUN_RESUMED = "RUN_RESUMED"
    RUN_COMPLETED = "RUN_COMPLETED"
    RUN_FAILED = "RUN_FAILED"


class Session(DomainModel):
    session_id: UUID = Field(default_factory=uuid4)
    schema_version: Literal[1] = 1
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    version: NonNegative = 0
    retention_policy: NonBlank = "unspecified"
    privacy_policy: NonBlank = "unspecified"
    memory: list[dict] = Field(default_factory=list)

    @field_validator("memory", mode="before")
    @classmethod
    def validate_memory(cls, value):
        return _json_value(value)

    @model_validator(mode="after")
    def validate_timestamps(self):
        if self.updated_at < self.created_at:
            raise ValueError("updated_at precedes created_at")
        return self


class ExecutionConfig(DomainModel):
    """Explicit non-secret execution configuration, not a provider client."""
    provider: NonBlank = "unspecified"
    model: NonBlank = "unspecified"
    skill: NonBlank | None = None
    retrieval: NonBlank = "none"
    tool_mode: Literal["local", "mcp"] = "local"
    token_budget: Positive | None = None
    reserved_output_tokens: NonNegative = 2048
    tool_schema_fingerprint: NonBlank | None = None

    @model_validator(mode="after")
    def validate_budget(self):
        if self.token_budget is not None and self.reserved_output_tokens >= self.token_budget:
            raise ValueError("Output reservation must be less than token budget")
        return self


class Run(DomainModel):
    """Track attempted/completed rounds and committed results independently.

    An attempted round starts before provider invocation. A completed round
    means a response was received, even if it is later rejected; a committed
    tool result is a recorded outcome, including a tool-reported failure. This
    model does not itself record or persist those outcomes.
    """

    run_id: UUID = Field(default_factory=uuid4)
    session_id: UUID
    parent_run_id: UUID | None = None
    schema_version: Literal[1] = 1
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    task: NonBlank
    workspace: NonBlank
    execution_config: ExecutionConfig = Field(default_factory=ExecutionConfig)
    status: RunStatus = RunStatus.PENDING
    version: NonNegative = 0
    max_steps: Positive = 8
    attempted_model_rounds: NonNegative = 0
    completed_model_rounds: NonNegative = 0
    committed_tool_results: NonNegative = 0
    owner_id: UUID | None = None
    owner_epoch: NonNegative = 0
    lease_until: datetime | None = None

    @model_validator(mode="after")
    def validate_invariants(self):
        if self.attempted_model_rounds > self.max_steps:
            raise ValueError("attempted rounds exceed max_steps")
        if self.completed_model_rounds > self.attempted_model_rounds:
            raise ValueError("completed rounds exceed attempted rounds")
        if self.updated_at < self.created_at:
            raise ValueError("updated_at precedes created_at")
        if self.parent_run_id == self.run_id:
            raise ValueError("A run cannot be its own parent")
        return self


class ExecutionEvent(DomainModel):
    event_id: UUID = Field(default_factory=uuid4)
    run_id: UUID
    operation_id: UUID = Field(default_factory=uuid4)
    schema_version: Literal[1] = 1
    seq: Positive
    timestamp: datetime = Field(default_factory=utc_now)
    event_type: EventType
    round_number: Positive | None = None
    tool_call_id: NonBlank | None = None
    payload: dict = Field(default_factory=dict)

    @field_validator("payload", mode="before")
    @classmethod
    def validate_payload(cls, value):
        return _json_value(value)


class Checkpoint(DomainModel):
    """Recovery data container, not an integrity check or a safe-resume proof."""
    checkpoint_id: UUID = Field(default_factory=uuid4)
    run_id: UUID
    schema_version: Literal[1] = 1
    created_at: datetime = Field(default_factory=utc_now)
    through_seq: Positive
    current_round: NonNegative
    execution_cursor: NonBlank = Field(repr=False)
    configuration_fingerprint: NonBlank = Field(repr=False)
    committed_model_responses: list[dict] = Field(default_factory=list, repr=False)
    pending_tools: list[dict] = Field(default_factory=list, repr=False)
    committed_tool_results: list[dict] = Field(default_factory=list, repr=False)
    raw_history: list[dict] = Field(default_factory=list, repr=False)
    initial_evidence: list[dict] = Field(default_factory=list, repr=False)
    usage: dict | None = Field(default=None, repr=False)
    checkpoint_sequence: Positive | None = None
    run_version: NonNegative | None = None
    run_status: RunStatus | None = None
    attempted_model_rounds: NonNegative | None = None
    completed_model_rounds: NonNegative | None = None
    committed_tool_count: NonNegative | None = None
    max_steps: Positive | None = None
    original_task: NonBlank | None = Field(default=None, repr=False)
    original_system_prompt: NonBlank | None = Field(default=None, repr=False)
    workspace_fingerprint: NonBlank | None = Field(default=None, repr=False)
    fingerprint_manifest: dict | None = Field(default=None, repr=False)
    active_evidence: list[dict] = Field(default_factory=list, repr=False)
    in_flight_operation_id: UUID | None = None
    in_flight_tool_call_id: NonBlank | None = Field(default=None, repr=False)
    model_operation_id: UUID | None = None
    model_operation_ids: list[str] = Field(default_factory=list)
    tool_operation_ids: dict = Field(default_factory=dict, repr=False)
    round_metrics: list[dict] = Field(default_factory=list, repr=False)
    checksum: NonBlank | None = None

    @field_validator("committed_model_responses", "pending_tools", "committed_tool_results",
                     "raw_history", "initial_evidence", "active_evidence", "round_metrics", "model_operation_ids", "tool_operation_ids", "fingerprint_manifest", "usage", mode="before")
    @classmethod
    def validate_json_values(cls, value):
        return _json_value(value)
