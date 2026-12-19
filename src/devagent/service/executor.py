"""Safe blocking executor interface and a cooperative local simulation."""

from dataclasses import dataclass
from threading import Event
from typing import Protocol

from .models import TaskStatus
from .registry import TaskRecord


_OUTCOME_STATUSES = frozenset({
    TaskStatus.COMPLETED, TaskStatus.FAILED,
    TaskStatus.CANCELLED, TaskStatus.INTERRUPTED,
})
_DIAGNOSTIC_CODES = frozenset({
    "simulated", "executor_failed", "executor_exception", "invalid_outcome",
    "cancelled_before_start", "cancelled_by_executor", "shutdown_cancelled",
})


@dataclass(frozen=True)
class ExecutionOutcome:
    status: TaskStatus
    diagnostic_code: str | None = None

    def __post_init__(self):
        if not isinstance(self.status, TaskStatus) or self.status not in _OUTCOME_STATUSES:
            raise ValueError("invalid execution outcome")
        if self.diagnostic_code is not None and self.diagnostic_code not in _DIAGNOSTIC_CODES:
            raise ValueError("invalid diagnostic code")


class TaskExecutor(Protocol):
    def execute(self, record: TaskRecord, cancellation: Event) -> ExecutionOutcome:
        """Run one task, observing the supplied cooperative cancellation signal."""
        ...


class SimulatedTaskExecutor:
    """Simulate bounded work without invoking a model or modifying a workspace."""

    def __init__(self, duration: float = 0.1):
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not 0 <= duration <= 30:
            raise ValueError("invalid simulation duration")
        self.duration = duration

    def execute(self, record: TaskRecord, cancellation: Event) -> ExecutionOutcome:
        if cancellation.wait(self.duration):
            return ExecutionOutcome(TaskStatus.CANCELLED, "cancelled_by_executor")
        return ExecutionOutcome(TaskStatus.COMPLETED, "simulated")
