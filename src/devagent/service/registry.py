"""Bounded in-memory registry for pending service tasks."""

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import UUID, uuid4

from .models import (
    TaskCreate,
    TaskStatus,
    TaskSummary,
)


class RegistryFullError(RuntimeError):
    """The service task registry has reached capacity."""


_TRANSITIONS = {
    TaskStatus.PENDING: {TaskStatus.RUNNING, TaskStatus.CANCELLED},
    TaskStatus.RUNNING: {TaskStatus.COMPLETED, TaskStatus.FAILED,
                         TaskStatus.INTERRUPTED, TaskStatus.CANCELLATION_REQUESTED},
    TaskStatus.CANCELLATION_REQUESTED: {TaskStatus.CANCELLED, TaskStatus.COMPLETED,
                                        TaskStatus.FAILED, TaskStatus.INTERRUPTED},
}
_TERMINAL = {TaskStatus.COMPLETED, TaskStatus.FAILED,
             TaskStatus.CANCELLED, TaskStatus.INTERRUPTED}


@dataclass(frozen=True)
class TaskRecord:

    request: TaskCreate
    workspace: Path
    editable_files: tuple[str, ...]
    summary: TaskSummary


class TaskRegistry:

    def __init__(self, max_tasks: int = 128):

        self._max_tasks = max_tasks
        self._records: dict[UUID, TaskRecord] = {}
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

            record = TaskRecord(
                request=request.model_copy(deep=True),
                workspace=workspace,
                editable_files=editable_files,
                summary=summary,
            )

            self._records[summary.task_id] = record

            return summary

    def get(
        self,
        task_id: UUID,
    ) -> TaskSummary | None:

        with self._lock:

            record = self._records.get(task_id)

            if record is None:
                return None

            return record.summary

    def get_record(self, task_id: UUID) -> TaskRecord | None:
        """Return a snapshot without exposing a mutable stored request."""
        with self._lock:
            record = self._records.get(task_id)
            if record is None:
                return None
            return replace(record, request=record.request.model_copy(deep=True))

    def transition(
        self,
        task_id: UUID,
        expected: set[TaskStatus],
        target: TaskStatus,
        *,
        diagnostic_code: str | None = None,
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
            if target not in _TERMINAL and diagnostic_code is not None:
                raise ValueError("diagnostic requires a terminal state")
            values = record.summary.model_dump()
            values["status"] = target
            now = datetime.now(timezone.utc)
            if target == TaskStatus.RUNNING:
                values["started_at"] = now
            if target in _TERMINAL:
                values["finished_at"] = now
                values["result_status"] = target.value
                values["diagnostic_code"] = diagnostic_code
            summary = TaskSummary.model_validate(values)
            self._records[task_id] = replace(record, summary=summary)
            return summary

    def list_tasks(self) -> list[TaskSummary]:

        with self._lock:

            return [
                record.summary
                for record in self._records.values()
            ]
