"""Request and response models for agent service tasks."""

from datetime import timedelta
from enum import Enum
from typing import Literal
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    CANCELLATION_REQUESTED = "cancellation_requested"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


class TaskEventType(str, Enum):
    TASK_CREATED = "task_created"
    TASK_STARTED = "task_started"
    TASK_CANCELLATION_REQUESTED = "task_cancellation_requested"
    TASK_CANCELLED = "task_cancelled"
    TASK_COMPLETED = "task_completed"
    TASK_FAILED = "task_failed"
    TASK_INTERRUPTED = "task_interrupted"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_RESOLVED = "approval_resolved"
    APPROVAL_CONSUMED = "approval_consumed"
    TASK_RESUMED = "task_resumed"


EVENT_STATUS = {
    TaskEventType.TASK_CREATED: TaskStatus.PENDING,
    TaskEventType.TASK_STARTED: TaskStatus.RUNNING,
    TaskEventType.TASK_CANCELLATION_REQUESTED: TaskStatus.CANCELLATION_REQUESTED,
    TaskEventType.TASK_CANCELLED: TaskStatus.CANCELLED,
    TaskEventType.TASK_COMPLETED: TaskStatus.COMPLETED,
    TaskEventType.TASK_FAILED: TaskStatus.FAILED,
    TaskEventType.TASK_INTERRUPTED: TaskStatus.INTERRUPTED,
}

DiagnosticCode = Literal[
    "simulated", "executor_failed", "executor_exception", "invalid_outcome",
    "cancelled_before_start", "cancelled_by_executor", "shutdown_cancelled",
]


class EventMetadata(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    diagnostic_code: DiagnosticCode | None = None
    approval_id: UUID | None = None
    operation: Literal["apply_patch", "run_tests"] | None = None
    approval_state: Literal["pending", "approved", "denied", "expired", "cancelled", "consumed"] | None = None


class TaskEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    task_id: UUID
    sequence: int = Field(ge=1, strict=True)
    event_type: TaskEventType
    timestamp: AwareDatetime
    status: TaskStatus
    metadata: EventMetadata = Field(default_factory=EventMetadata)

    @model_validator(mode="after")
    def validate_event(self):
        allowed = {
            TaskEventType.APPROVAL_REQUESTED: {TaskStatus.WAITING_APPROVAL},
            TaskEventType.APPROVAL_RESOLVED: {TaskStatus.WAITING_APPROVAL, TaskStatus.CANCELLATION_REQUESTED},
            TaskEventType.APPROVAL_CONSUMED: {TaskStatus.WAITING_APPROVAL},
            TaskEventType.TASK_RESUMED: {TaskStatus.RUNNING},
        }
        if self.status not in allowed.get(self.event_type, {EVENT_STATUS.get(self.event_type)}):
            raise ValueError("event type does not match task status")
        if self.timestamp.utcoffset() != timedelta(0):
            raise ValueError("event timestamp must be UTC")
        return self


class TaskCreate(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    task: str = Field(
        min_length=1,
        max_length=4096,
    )

    kind: Literal["repair"] = "repair"

    workspace: str = Field(
        default=".",
        min_length=1,
        max_length=1024,
    )

    editable_files: list[str] = Field(
        min_length=1,
        max_length=10,
    )

    strategy: Literal["single", "multi"] = "single"

    max_attempts: int = Field(
        default=3,
        ge=1,
        le=5,
    )

    max_model_calls: int | None = Field(
        default=None,
        ge=1,
        le=16,
    )

    @model_validator(mode="after")
    def validate_task(self):

        if not self.task.strip():
            raise ValueError("task must not be empty")

        if len(self.task.encode("utf-8")) > 4096:
            raise ValueError("task is too large")

        if len(set(self.editable_files)) != len(
            self.editable_files
        ):
            raise ValueError(
                "editable files must be unique"
            )

        if (
            self.strategy == "single"
            and self.max_model_calls is not None
        ):
            raise ValueError(
                "max_model_calls requires multi strategy"
            )

        return self

    @property
    def model_call_limit(self) -> int:

        if self.strategy == "single":
            return self.max_attempts

        if self.max_model_calls is not None:
            return self.max_model_calls

        return 3 * self.max_attempts + 1


class TaskSummary(BaseModel):

    model_config = ConfigDict(
        frozen=True,
    )

    task_id: UUID
    kind: Literal["repair"]
    status: TaskStatus
    strategy: Literal["single", "multi"]
    model_call_limit: int
    created_at: AwareDatetime
    started_at: AwareDatetime | None = None
    finished_at: AwareDatetime | None = None
    result_status: Literal["completed", "failed", "cancelled", "interrupted"] | None = None
    diagnostic_code: DiagnosticCode | None = None


class HealthResponse(BaseModel):

    status: str = "ok"
    execution_enabled: bool = False
    execution_mode: Literal["disabled", "simulated"] = "disabled"
