"""Request and response models for agent service tasks."""

from datetime import timedelta
from enum import Enum
from typing import Literal
from uuid import UUID

from devagent.coding.repair import RepairStatus
from devagent.coding.test_execution import CaseOutcome, SuiteStatus
from devagent.orchestration.state import WorkflowStatus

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
    MODEL_CALL_STARTED = "model_call_started"
    MODEL_CALL_COMPLETED = "model_call_completed"
    MODEL_CALL_FAILED = "model_call_failed"
    TOOL_CALL_STARTED = "tool_call_started"
    TOOL_CALL_COMPLETED = "tool_call_completed"
    TOOL_CALL_FAILED = "tool_call_failed"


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
        for event_type in (
            TaskEventType.MODEL_CALL_STARTED, TaskEventType.MODEL_CALL_COMPLETED,
            TaskEventType.MODEL_CALL_FAILED, TaskEventType.TOOL_CALL_STARTED,
            TaskEventType.TOOL_CALL_COMPLETED, TaskEventType.TOOL_CALL_FAILED,
        ):
            allowed[event_type] = {TaskStatus.RUNNING, TaskStatus.CANCELLATION_REQUESTED}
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

    allow_model_data: bool = False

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


class _SafeSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SuiteSummary(_SafeSummary):
    status: SuiteStatus
    total_cases: int = Field(ge=0, strict=True)
    outcomes: dict[CaseOutcome, int]
    success: bool = Field(strict=True)

    @model_validator(mode="after")
    def validate_counts(self):
        if any(type(count) is not int or count < 0 for count in self.outcomes.values()):
            raise ValueError("invalid outcome counts")
        if sum(self.outcomes.values()) != self.total_cases:
            raise ValueError("outcome counts do not match total")
        if self.success and (
            self.status is not SuiteStatus.PASSED
            or self.total_cases == 0
            or self.outcomes.get(CaseOutcome.PASSED, 0) != self.total_cases
        ):
            raise ValueError("successful suite requires passing tests")
        return self


class ComparisonSummary(_SafeSummary):
    fixed: int = Field(ge=0, strict=True)
    regressed: int = Field(ge=0, strict=True)
    removed: int = Field(ge=0, strict=True)
    added: int = Field(ge=0, strict=True)
    same_image: bool = Field(strict=True)


class ApiUsageSummary(_SafeSummary):
    attempted: int = Field(ge=0, strict=True)
    complete: int = Field(ge=0, strict=True)
    known_prompt_tokens: int | None = Field(ge=0, default=None, strict=True)
    known_completion_tokens: int | None = Field(ge=0, default=None, strict=True)
    known_total_tokens: int | None = Field(ge=0, default=None, strict=True)
    actual_prompt_tokens: int | None = Field(ge=0, default=None, strict=True)
    actual_completion_tokens: int | None = Field(ge=0, default=None, strict=True)
    actual_total_tokens: int | None = Field(ge=0, default=None, strict=True)


class RoleUsageCounts(_SafeSummary):
    attempted_calls: int = Field(ge=0, strict=True)
    completed_calls: int = Field(ge=0, strict=True)
    usage_covered_calls: int = Field(ge=0, strict=True)
    known_total_tokens: int | None = Field(ge=0, default=None, strict=True)
    actual_prompt_tokens: int | None = Field(ge=0, default=None, strict=True)
    actual_completion_tokens: int | None = Field(ge=0, default=None, strict=True)
    actual_total_tokens: int | None = Field(ge=0, default=None, strict=True)


class RuntimeBudgetSummary(_SafeSummary):
    max_model_calls: int = Field(ge=1, strict=True)
    attempted_model_calls: int = Field(ge=0, strict=True)
    remaining_model_calls: int = Field(ge=0, strict=True)


class RoleUsageSummary(_SafeSummary):
    planner: RoleUsageCounts
    coder: RoleUsageCounts
    reviewer: RoleUsageCounts
    tester: RoleUsageCounts
    total: RoleUsageCounts
    budget: RuntimeBudgetSummary


class ProposalAttemptSummary(_SafeSummary):
    attempt: int = Field(ge=1, strict=True)
    workflow_id: UUID | None
    status: WorkflowStatus
    dispatch_order: tuple[Literal["plan", "propose", "review"], ...]
    message_count: int = Field(ge=0, strict=True)
    artifact_count: int = Field(ge=0, strict=True)


class MultiAgentSummary(_SafeSummary):
    proposal_attempts: tuple[ProposalAttemptSummary, ...] = Field(max_length=5)
    review_rejections: int = Field(ge=0, strict=True)
    budget_denials: int = Field(ge=0, strict=True)
    tester_status: Literal["not_run", "unavailable", "completed"]
    role_usage: RoleUsageSummary


class RuntimeSummary(_SafeSummary):
    repair_status: RepairStatus
    approval_outcome: Literal["denied", "expired"] | None = None
    repair_verified: bool = Field(strict=True)
    model_attempts: int = Field(ge=0, strict=True)
    applied_patches: int = Field(ge=0, strict=True)
    write_attempted: bool = Field(strict=True)
    baseline: SuiteSummary | None
    latest: SuiteSummary | None
    comparison: ComparisonSummary | None
    api_usage: ApiUsageSummary
    multi_agent: MultiAgentSummary | None = None

    @model_validator(mode="after")
    def validate_verification(self):
        if self.repair_verified != (self.repair_status is RepairStatus.VERIFIED):
            raise ValueError("repair verification does not match status")
        if self.repair_verified and (
            self.baseline is None or self.latest is None or not self.latest.success
            or self.comparison is None
        ):
            raise ValueError("repair verification requires test evidence")
        if self.repair_verified and (
            self.baseline.status is not SuiteStatus.FAILED
            or any(self.baseline.outcomes.get(outcome, 0) for outcome in (
                CaseOutcome.SKIPPED, CaseOutcome.NOT_RUN, CaseOutcome.XPASSED,
            ))
            or self.comparison.fixed == 0
            or self.comparison.regressed != 0
            or self.comparison.removed != 0
            or self.comparison.added != 0
            or not self.comparison.same_image
        ):
            raise ValueError("repair verification requires a valid test comparison")
        return self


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
    runtime_summary: RuntimeSummary | None = None


class HealthResponse(BaseModel):

    status: str = "ok"
    execution_enabled: bool = False
    execution_mode: Literal["disabled", "simulated", "runtime"] = "disabled"
