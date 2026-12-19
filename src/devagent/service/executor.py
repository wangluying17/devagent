"""Safe blocking executor interface and a cooperative local simulation."""

from dataclasses import dataclass
import hashlib
import json
from threading import Event
from typing import Protocol

from .approvals import ApprovalOperation, ApprovalState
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


class SimulatedApprovalExecutor:
    """Demonstrate two approvals without executing either operation."""

    def execute(self, record: TaskRecord, cancellation: Event) -> ExecutionOutcome:
        raise RuntimeError("approval coordinator is required")

    def execute_with_approval(self, record: TaskRecord, cancellation: Event, coordinator) -> ExecutionOutcome:
        operations = (
            (ApprovalOperation.APPLY_PATCH, "Synthetic patch preview: no files will be modified."),
            (ApprovalOperation.RUN_TESTS, "Synthetic test preview: no tests or commands will be run."),
        )
        for operation, preview in operations:
            if cancellation.is_set():
                return ExecutionOutcome(TaskStatus.CANCELLED, "cancelled_by_executor")
            canonical = json.dumps(
                {"task_id": str(record.summary.task_id), "workspace": str(record.workspace),
                 "operation": operation.value, "preview": preview},
                sort_keys=True, ensure_ascii=True, separators=(",", ":"),
            ).encode("utf-8")
            digest = hashlib.sha256(canonical).hexdigest()
            decision = coordinator.request(record.summary.task_id, operation, digest, preview, cancellation)
            if decision is ApprovalState.CANCELLED or cancellation.is_set():
                return ExecutionOutcome(TaskStatus.CANCELLED, "cancelled_by_executor")
            if decision is not ApprovalState.CONSUMED:
                return ExecutionOutcome(TaskStatus.FAILED, "executor_failed")
        if cancellation.is_set():
            return ExecutionOutcome(TaskStatus.CANCELLED, "cancelled_by_executor")
        return ExecutionOutcome(TaskStatus.COMPLETED, "simulated")
