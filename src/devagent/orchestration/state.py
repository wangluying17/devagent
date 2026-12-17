
"""Task execution states and validated transitions."""

from enum import Enum
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from devagent.orchestration.tasks import TaskId


MAX_TASK_OUTPUT_CHARS = 16384

TaskOutput = Annotated[
    str,
    Field(
        min_length=1,
        max_length=MAX_TASK_OUTPUT_CHARS,
    ),
]


class TaskStatus(str, Enum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    INTERRUPTED = "interrupted"
    CANCELLED = "cancelled"


class WorkflowStatus(str, Enum):
    COMPLETED = "completed"
    FAILED = "failed"
    WAITING_APPROVAL = "waiting_approval"
    INTERRUPTED = "interrupted"


class ExecutionOutcome(str, Enum):
    COMPLETED = "completed"
    FAILED = "failed"
    WAITING_APPROVAL = "waiting_approval"
    INTERRUPTED = "interrupted"


class TaskDiagnostic(str, Enum):
    DEPENDENCY_FAILED = "dependency_failed"
    REPORTED_FAILURE = "reported_failure"
    APPROVAL_REQUIRED = "approval_required"
    EXECUTOR_INTERRUPTED = "executor_interrupted"
    EXECUTOR_EXCEPTION = "executor_exception"
    INVALID_EXECUTOR_RESULT = "invalid_executor_result"
    CANCELLED = "cancelled"


class TaskTransitionError(ValueError):
    """Illegal workflow task state transition."""


class TaskExecutionResult(BaseModel):
    """Structured result returned by a task executor."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    outcome: ExecutionOutcome
    output: TaskOutput | None = None

    @model_validator(mode="after")
    def validate_output(self):

        if self.outcome is ExecutionOutcome.COMPLETED:

            if (
                self.output is None
                or not self.output.strip()
            ):
                raise ValueError(
                    "completed execution requires output"
                )

        elif self.output is not None:

            raise ValueError(
                "incomplete execution cannot "
                "provide committed output"
            )

        return self


_ALLOWED_DIAGNOSTICS = {
    TaskStatus.FAILED: {
        TaskDiagnostic.REPORTED_FAILURE,
    },
    TaskStatus.BLOCKED: {
        TaskDiagnostic.DEPENDENCY_FAILED,
    },
    TaskStatus.WAITING_APPROVAL: {
        TaskDiagnostic.APPROVAL_REQUIRED,
    },
    TaskStatus.INTERRUPTED: {
        TaskDiagnostic.EXECUTOR_INTERRUPTED,
        TaskDiagnostic.EXECUTOR_EXCEPTION,
        TaskDiagnostic.INVALID_EXECUTOR_RESULT,
    },
    TaskStatus.CANCELLED: {
        TaskDiagnostic.CANCELLED,
    },
}


_NOT_STARTED = {
    TaskStatus.PENDING,
    TaskStatus.READY,
    TaskStatus.BLOCKED,
    TaskStatus.CANCELLED,
}


class TaskState(BaseModel):
    """Immutable state of a workflow task."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    task_id: TaskId

    status: TaskStatus = TaskStatus.PENDING

    attempts: int = Field(
        default=0,
        strict=True,
        ge=0,
    )

    output: TaskOutput | None = None

    diagnostic: TaskDiagnostic | None = None

    @model_validator(mode="after")
    def validate_state(self):

        if self.status in _NOT_STARTED:

            if self.attempts != 0:
                raise ValueError(
                    "unstarted task cannot have attempts"
                )

        elif self.attempts < 1:

            raise ValueError(
                "started task requires an attempt"
            )

        if self.status is TaskStatus.COMPLETED:

            if (
                self.output is None
                or not self.output.strip()
            ):
                raise ValueError(
                    "completed task requires output"
                )

        elif self.output is not None:

            raise ValueError(
                "only completed tasks have output"
            )

        allowed = _ALLOWED_DIAGNOSTICS.get(
            self.status,
            {None},
        )

        if self.diagnostic not in allowed:

            raise ValueError(
                "invalid diagnostic for task status"
            )

        return self


_TRANSITIONS = {
    TaskStatus.PENDING: {
        TaskStatus.READY,
        TaskStatus.BLOCKED,
        TaskStatus.CANCELLED,
    },
    TaskStatus.READY: {
        TaskStatus.RUNNING,
        TaskStatus.CANCELLED,
    },
    TaskStatus.RUNNING: {
        TaskStatus.COMPLETED,
        TaskStatus.FAILED,
        TaskStatus.WAITING_APPROVAL,
        TaskStatus.INTERRUPTED,
    },
    TaskStatus.WAITING_APPROVAL: set(),
    TaskStatus.INTERRUPTED: set(),
    TaskStatus.COMPLETED: set(),
    TaskStatus.FAILED: set(),
    TaskStatus.BLOCKED: set(),
    TaskStatus.CANCELLED: set(),
}


def transition_task(
    state: TaskState,
    target: TaskStatus,
    *,
    output: str | None = None,
    diagnostic: TaskDiagnostic | None = None,
) -> TaskState:
    """Perform a validated immutable state transition."""

    current = TaskState.model_validate(
        state.model_dump()
    )

    if (
        not isinstance(target, TaskStatus)
        or target not in _TRANSITIONS[current.status]
    ):
        raise TaskTransitionError(
            f"invalid task transition: "
            f"{current.status.value} -> {target}"
        )

    attempts = current.attempts

    if target is TaskStatus.RUNNING:
        attempts += 1

    return TaskState(
        task_id=current.task_id,
        status=target,
        attempts=attempts,
        output=output,
        diagnostic=diagnostic,
    )
