"""Bounded in-memory registry for pending service tasks."""

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock
from time import monotonic
from uuid import UUID, uuid4

from .approvals import (
    ApprovalConflict, ApprovalDecision, ApprovalOperation, ApprovalState, ApprovalTicket,
    cancel_approval as cancel_ticket, consume_approval as consume_ticket,
    create_approval as create_ticket, expire_approval as expire_ticket,
    resolve_approval as resolve_ticket,
)

from .models import (
    EVENT_STATUS,
    EventMetadata,
    TaskCreate,
    TaskEvent,
    TaskEventType,
    TaskStatus,
    TaskSummary,
)


class RegistryFullError(RuntimeError):
    """The service task registry has reached capacity."""


class ApprovalNotFoundError(LookupError):
    """Task or approval does not exist."""


_TRANSITIONS = {
    TaskStatus.PENDING: {TaskStatus.RUNNING, TaskStatus.CANCELLED},
    TaskStatus.RUNNING: {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.WAITING_APPROVAL,
                         TaskStatus.INTERRUPTED, TaskStatus.CANCELLATION_REQUESTED},
    TaskStatus.WAITING_APPROVAL: {TaskStatus.RUNNING, TaskStatus.CANCELLATION_REQUESTED},
    TaskStatus.CANCELLATION_REQUESTED: {TaskStatus.CANCELLED, TaskStatus.COMPLETED,
                                        TaskStatus.FAILED, TaskStatus.INTERRUPTED},
}
_TERMINAL = {TaskStatus.COMPLETED, TaskStatus.FAILED,
             TaskStatus.CANCELLED, TaskStatus.INTERRUPTED}
_EVENT_TYPES = {status: event_type for event_type, status in EVENT_STATUS.items()}


@dataclass(frozen=True)
class TaskRecord:

    request: TaskCreate
    workspace: Path
    editable_files: tuple[str, ...]
    summary: TaskSummary
    events: tuple[TaskEvent, ...] = ()
    latest_sequence: int = 0


@dataclass(frozen=True)
class EventSnapshot:
    events: tuple[TaskEvent, ...]
    earliest_sequence: int
    latest_sequence: int
    status: TaskStatus


class TaskRegistry:

    def __init__(self, max_tasks: int = 128, event_history_capacity: int = 128,
                 approval_history_capacity: int = 16):

        if type(event_history_capacity) is not int or not 1 <= event_history_capacity <= 1000:
            raise ValueError("invalid event history capacity")

        self._max_tasks = max_tasks
        self._event_history_capacity = event_history_capacity
        if type(approval_history_capacity) is not int or not 1 <= approval_history_capacity <= 1000:
            raise ValueError("invalid approval capacity")
        self._approval_history_capacity = approval_history_capacity
        self._records: dict[UUID, TaskRecord] = {}
        self._approvals: dict[UUID, list[ApprovalTicket]] = {}
        self._approval_signals: dict[UUID, Event] = {}
        self._runtime_operations: dict[UUID, tuple[UUID, str, str | None]] = {}
        self._lock = Lock()

    def create(
        self,
        request: TaskCreate,
        workspace: Path,
        editable_files: tuple[str, ...],
    ) -> TaskSummary:

        with self._lock:

            if len(self._records) >= self._max_tasks:
                raise RegistryFullError(
                    "task registry is full"
                )

            summary = TaskSummary(
                task_id=uuid4(),
                kind=request.kind,
                status=TaskStatus.PENDING,
                strategy=request.strategy,
                model_call_limit=(
                    request.model_call_limit
                ),
                created_at=datetime.now(timezone.utc),
            )

            event = TaskEvent(
                task_id=summary.task_id,
                sequence=1,
                event_type=TaskEventType.TASK_CREATED,
                timestamp=summary.created_at,
                status=TaskStatus.PENDING,
            )
            record = TaskRecord(
                request=request.model_copy(deep=True),
                workspace=workspace,
                editable_files=editable_files,
                summary=summary,
                events=(event,),
                latest_sequence=1,
            )

            self._records[summary.task_id] = record
            self._approvals[summary.task_id] = []

            return summary.model_copy(deep=True)

    def get(
        self,
        task_id: UUID,
    ) -> TaskSummary | None:

        with self._lock:

            record = self._records.get(task_id)

            if record is None:
                return None

            return record.summary.model_copy(deep=True)

    def get_record(self, task_id: UUID) -> TaskRecord | None:
        """Return a snapshot without exposing a mutable stored request."""
        with self._lock:
            record = self._records.get(task_id)
            if record is None:
                return None
            return replace(record, request=record.request.model_copy(deep=True),
                           summary=record.summary.model_copy(deep=True))

    def transition(
        self,
        task_id: UUID,
        expected: set[TaskStatus],
        target: TaskStatus,
        *,
        diagnostic_code: str | None = None,
        runtime_summary: dict | None = None,
    ) -> TaskSummary | None:
        """Atomically compare the current state and perform a validated transition."""
        if not isinstance(target, TaskStatus):
            raise ValueError("invalid task status")
        with self._lock:
            record = self._records.get(task_id)
            if record is None or record.summary.status not in expected:
                return None
            current = record.summary.status
            if target not in _TRANSITIONS.get(current, set()):
                raise ValueError("invalid task transition")
            if target == TaskStatus.WAITING_APPROVAL:
                raise ValueError("approval must be created atomically")
            if current == TaskStatus.WAITING_APPROVAL and target == TaskStatus.RUNNING:
                raise ValueError("approval must be resumed atomically")
            if target not in _TERMINAL and diagnostic_code is not None:
                raise ValueError("diagnostic requires a terminal state")
            if target not in _TERMINAL and runtime_summary is not None:
                raise ValueError("runtime summary requires a terminal state")
            if current == TaskStatus.WAITING_APPROVAL and target == TaskStatus.CANCELLATION_REQUESTED:
                self._invalidate_active_locked(task_id)
                record = self._records[task_id]
            values = record.summary.model_dump()
            values["status"] = target
            now = datetime.now(timezone.utc)
            if target == TaskStatus.RUNNING:
                values["started_at"] = now
            if target in _TERMINAL:
                values["finished_at"] = now
                values["result_status"] = target.value
                values["diagnostic_code"] = diagnostic_code
                values["runtime_summary"] = runtime_summary
            summary = TaskSummary.model_validate(values)
            event = TaskEvent(
                task_id=task_id,
                sequence=record.latest_sequence + 1,
                event_type=_EVENT_TYPES[target],
                timestamp=now,
                status=target,
                metadata=EventMetadata(diagnostic_code=diagnostic_code),
            )
            events = (*record.events, event)[-self._event_history_capacity:]
            self._records[task_id] = replace(
                record, summary=summary, events=events, latest_sequence=event.sequence,
            )
            return summary.model_copy(deep=True)

    def begin_runtime_operation(self, task_id: UUID, kind: str, operation: str | None = None) -> UUID | None:
        """Commit a start boundary while cancellation is serialized by the same lock."""
        if kind not in {"model", "tool"} or (kind == "model" and operation is not None) or (
            kind == "tool" and operation not in {"apply_patch", "run_tests"}
        ):
            raise ValueError("invalid runtime operation")
        with self._lock:
            record = self._records.get(task_id)
            if record is None or record.summary.status is not TaskStatus.RUNNING:
                return None
            token = uuid4()
            event_type = (TaskEventType.MODEL_CALL_STARTED if kind == "model"
                          else TaskEventType.TOOL_CALL_STARTED)
            self._event_locked(task_id, event_type, TaskStatus.RUNNING,
                               EventMetadata(operation=operation))
            self._runtime_operations[token] = (task_id, kind, operation)
            return token

    def end_runtime_operation(self, task_id: UUID, token: UUID, succeeded: bool) -> None:
        """Record one observed completion for an operation whose start was committed."""
        if type(succeeded) is not bool:
            raise ValueError("invalid operation result")
        with self._lock:
            operation = self._runtime_operations.get(token)
            if operation is None or operation[0] != task_id:
                raise ValueError("unknown runtime operation")
            record = self._records[task_id]
            _, kind, tool_name = operation
            event_type = {
                ("model", True): TaskEventType.MODEL_CALL_COMPLETED,
                ("model", False): TaskEventType.MODEL_CALL_FAILED,
                ("tool", True): TaskEventType.TOOL_CALL_COMPLETED,
                ("tool", False): TaskEventType.TOOL_CALL_FAILED,
            }[(kind, succeeded)]
            self._event_locked(task_id, event_type, record.summary.status,
                               EventMetadata(operation=tool_name))
            del self._runtime_operations[token]

    def _event_locked(self, task_id, event_type, status, metadata):
        record = self._records[task_id]
        event = TaskEvent(task_id=task_id, sequence=record.latest_sequence + 1,
                          event_type=event_type, timestamp=datetime.now(timezone.utc),
                          status=status, metadata=metadata)
        self._records[task_id] = replace(record,
            events=(*record.events, event)[-self._event_history_capacity:],
            latest_sequence=event.sequence)

    def _ticket_locked(self, task_id, approval_id):
        for i, ticket in enumerate(self._approvals.get(task_id, ())):
            if ticket.view.approval_id == approval_id:
                return i, ticket
        raise ApprovalNotFoundError("approval not found")

    def _store_ticket_locked(self, task_id, index, previous, updated):
        if updated == previous:
            return
        self._approvals[task_id][index] = updated
        view = updated.view
        kind = (TaskEventType.APPROVAL_CONSUMED if view.state == ApprovalState.CONSUMED
                else TaskEventType.APPROVAL_RESOLVED)
        self._event_locked(task_id, kind, self._records[task_id].summary.status,
            EventMetadata(approval_id=view.approval_id, operation=view.operation.value,
                          approval_state=view.state.value))
        self._approval_signals[view.approval_id].set()

    def _invalidate_active_locked(self, task_id):
        for index, ticket in enumerate(self._approvals.get(task_id, ())):
            if ticket.view.state in {ApprovalState.PENDING, ApprovalState.APPROVED}:
                updated = cancel_ticket(ticket, now=datetime.now(timezone.utc), tick=monotonic())
                self._store_ticket_locked(task_id, index, ticket, updated)

    def request_approval(self, task_id, operation, operation_digest, preview, ttl_seconds):
        with self._lock:
            record = self._records.get(task_id)
            if record is None:
                raise ApprovalNotFoundError("task not found")
            if record.summary.status != TaskStatus.RUNNING:
                raise ApprovalConflict("task is not running")
            approvals = self._approvals[task_id]
            if any(t.view.state in {ApprovalState.PENDING, ApprovalState.APPROVED} for t in approvals):
                raise ApprovalConflict("approval already active")
            if len(approvals) >= self._approval_history_capacity:
                raise ApprovalConflict("approval history is full")
            ticket = create_ticket(task_id=task_id, operation=operation, operation_digest=operation_digest,
                                   preview=preview, ttl_seconds=ttl_seconds,
                                   now=datetime.now(timezone.utc), tick=monotonic())
            values = record.summary.model_dump()
            values["status"] = TaskStatus.WAITING_APPROVAL
            summary = TaskSummary.model_validate(values)
            self._records[task_id] = replace(record, summary=summary)
            approvals.append(ticket)
            self._approval_signals[ticket.view.approval_id] = Event()
            self._event_locked(task_id, TaskEventType.APPROVAL_REQUESTED, TaskStatus.WAITING_APPROVAL,
                EventMetadata(approval_id=ticket.view.approval_id, operation=ticket.view.operation.value,
                              approval_state=ticket.view.state.value))
            return ticket

    def list_approvals(self, task_id):
        with self._lock:
            if task_id not in self._records:
                return None
            return tuple(ticket.view for ticket in self._approvals[task_id])

    def get_approval(self, task_id, approval_id):
        with self._lock:
            try:
                return self._ticket_locked(task_id, approval_id)[1].view
            except ApprovalNotFoundError:
                return None

    def approval_event(self, task_id, approval_id):
        with self._lock:
            _, ticket = self._ticket_locked(task_id, approval_id)
            return self._approval_signals[ticket.view.approval_id]

    def resolve_approval(self, task_id, approval_id, decision: ApprovalDecision):
        with self._lock:
            index, ticket = self._ticket_locked(task_id, approval_id)
            if self._records[task_id].summary.status != TaskStatus.WAITING_APPROVAL:
                raise ApprovalConflict("task is not awaiting approval")
            updated = resolve_ticket(ticket, decision, now=datetime.now(timezone.utc), tick=monotonic())
            self._store_ticket_locked(task_id, index, ticket, updated)
            return updated.view

    def consume_approval(self, task_id, approval_id, operation_digest):
        with self._lock:
            index, ticket = self._ticket_locked(task_id, approval_id)
            if self._records[task_id].summary.status != TaskStatus.WAITING_APPROVAL:
                raise ApprovalConflict("task is not awaiting approval")
            updated = consume_ticket(ticket, operation_digest=operation_digest,
                                     now=datetime.now(timezone.utc), tick=monotonic())
            self._store_ticket_locked(task_id, index, ticket, updated)
            return updated.view

    def expire_approval(self, task_id, approval_id):
        with self._lock:
            index, ticket = self._ticket_locked(task_id, approval_id)
            updated = expire_ticket(ticket, now=datetime.now(timezone.utc), tick=monotonic())
            self._store_ticket_locked(task_id, index, ticket, updated)
            return updated.view

    def resume_after_approval(self, task_id, approval_id):
        with self._lock:
            _, ticket = self._ticket_locked(task_id, approval_id)
            record = self._records[task_id]
            if record.summary.status != TaskStatus.WAITING_APPROVAL:
                return None
            if self._approvals[task_id][-1].view.approval_id != approval_id:
                raise ApprovalConflict("approval does not match current operation")
            if ticket.view.state not in {ApprovalState.CONSUMED, ApprovalState.DENIED, ApprovalState.EXPIRED}:
                raise ApprovalConflict("approval remains active")
            values = record.summary.model_dump()
            values["status"] = TaskStatus.RUNNING
            summary = TaskSummary.model_validate(values)
            self._records[task_id] = replace(record, summary=summary)
            self._event_locked(task_id, TaskEventType.TASK_RESUMED, TaskStatus.RUNNING, EventMetadata())
            return summary.model_copy(deep=True)

    def abort_waiting(self, task_id):
        with self._lock:
            record = self._records.get(task_id)
            if record is None or record.summary.status != TaskStatus.WAITING_APPROVAL:
                return None
            self._invalidate_active_locked(task_id)
            record = self._records[task_id]
            values = record.summary.model_dump()
            values["status"] = TaskStatus.RUNNING
            summary = TaskSummary.model_validate(values)
            self._records[task_id] = replace(record, summary=summary)
            self._event_locked(task_id, TaskEventType.TASK_RESUMED, TaskStatus.RUNNING, EventMetadata())
            return summary.model_copy(deep=True)

    def events_after(self, task_id: UUID, after: int = 0) -> EventSnapshot | None:
        """Return a consistent, immutable snapshot of retained task events."""
        if type(after) is not int or after < 0:
            raise ValueError("invalid event cursor")
        with self._lock:
            record = self._records.get(task_id)
            if record is None:
                return None
            return EventSnapshot(
                events=tuple(event for event in record.events if event.sequence > after),
                earliest_sequence=record.events[0].sequence,
                latest_sequence=record.latest_sequence,
                status=record.summary.status,
            )

    def list_tasks(self) -> list[TaskSummary]:

        with self._lock:

            return [
                record.summary.model_copy(deep=True)
                for record in self._records.values()
            ]
