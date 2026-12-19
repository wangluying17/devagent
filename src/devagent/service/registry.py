"""Bounded in-memory registry for pending service tasks."""

from dataclasses import dataclass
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

    def list_tasks(self) -> list[TaskSummary]:

        with self._lock:

            return [
                record.summary
                for record in self._records.values()
            ]