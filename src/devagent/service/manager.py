"""Bounded background task execution with cooperative cancellation."""

import asyncio
from pathlib import Path
from threading import Event
from uuid import UUID

from .executor import ExecutionOutcome, TaskExecutor
from .models import TaskCreate, TaskStatus, TaskSummary
from .registry import TaskRegistry


class TaskQueueFullError(RuntimeError):
    """No queue slot is available."""


class TaskManagerClosedError(RuntimeError):
    """The manager is not accepting tasks."""


class TaskNotFoundError(LookupError):
    """The task does not exist."""


class TaskConflictError(RuntimeError):
    """The task is already terminal."""


class TaskManager:
    def __init__(self, registry: TaskRegistry, executor: TaskExecutor | None, *,
                 max_concurrency: int = 2, queue_capacity: int = 32):
        if type(max_concurrency) is not int or not 1 <= max_concurrency <= 32:
            raise ValueError("invalid concurrency")
        if type(queue_capacity) is not int or not 1 <= queue_capacity <= 1000:
            raise ValueError("invalid queue capacity")
        self.registry = registry
        self.executor = executor
        self.max_concurrency = max_concurrency
        self.queue_capacity = queue_capacity
        self._queue: asyncio.Queue[UUID | None] = asyncio.Queue(maxsize=queue_capacity)
        self._signals: dict[UUID, Event] = {}
        self._workers: list[asyncio.Task] = []
        self._started = False
        self._closing = False
        self._shutdown_task: asyncio.Task | None = None

    async def start(self) -> None:
        if self._closing:
            raise TaskManagerClosedError("manager is closed")
        if self._started:
            return
        self._started = True
        if self.executor is not None:
            self._workers = [asyncio.create_task(self._worker()) for _ in range(self.max_concurrency)]

    async def submit(self, request: TaskCreate, workspace: Path,
                     editable_files: tuple[str, ...]) -> TaskSummary:
        if self._closing or (self.executor is not None and not self._started):
            raise TaskManagerClosedError("manager is not accepting tasks")
        # No await occurs between the capacity check, registry write and enqueue.
        if self.executor is not None and self._queue.full():
            raise TaskQueueFullError("task queue is full")
        summary = self.registry.create(request, workspace, editable_files)
        if self.executor is not None:
            self._signals[summary.task_id] = Event()
            self._queue.put_nowait(summary.task_id)
        return summary

    def get(self, task_id: UUID) -> TaskSummary | None:
        return self.registry.get(task_id)

    async def cancel(self, task_id: UUID) -> TaskSummary:
        summary = self.registry.get(task_id)
        if summary is None:
            raise TaskNotFoundError("task not found")
        if summary.status == TaskStatus.PENDING:
            changed = self.registry.transition(task_id, {TaskStatus.PENDING}, TaskStatus.CANCELLED,
                                               diagnostic_code="cancelled_before_start")
            if changed is not None:
                return changed
            return await self.cancel(task_id)
        if summary.status == TaskStatus.RUNNING:
            changed = self.registry.transition(task_id, {TaskStatus.RUNNING}, TaskStatus.CANCELLATION_REQUESTED)
            if changed is not None:
                signal = self._signals.get(task_id)
                if signal is not None:
                    signal.set()
                return changed
            return await self.cancel(task_id)
        if summary.status == TaskStatus.CANCELLATION_REQUESTED:
            return summary
        raise TaskConflictError("task is already terminal")

    def _execute(self, task_id: UUID, signal: Event) -> ExecutionOutcome:
        try:
            record = self.registry.get_record(task_id)
            if record is None:
                return ExecutionOutcome(TaskStatus.INTERRUPTED, "executor_exception")
            result = self.executor.execute(record, signal)
            if not isinstance(result, ExecutionOutcome):
                return ExecutionOutcome(TaskStatus.INTERRUPTED, "invalid_outcome")
            return ExecutionOutcome(result.status, result.diagnostic_code)
        except BaseException:
            return ExecutionOutcome(TaskStatus.INTERRUPTED, "executor_exception")

    async def _worker(self) -> None:
        while True:
            task_id = await self._queue.get()
            try:
                if task_id is None:
                    return
                if self._closing:
                    self.registry.transition(task_id, {TaskStatus.PENDING}, TaskStatus.CANCELLED,
                                             diagnostic_code="shutdown_cancelled")
                    self._signals.pop(task_id, None)
                    continue
                claimed = self.registry.transition(task_id, {TaskStatus.PENDING}, TaskStatus.RUNNING)
                if claimed is None:
                    self._signals.pop(task_id, None)
                    continue
                signal = self._signals[task_id]
                outcome = await asyncio.to_thread(self._execute, task_id, signal)
                current = self.registry.get(task_id)
                if (outcome.status == TaskStatus.CANCELLED and current is not None
                        and current.status == TaskStatus.RUNNING):
                    outcome = ExecutionOutcome(TaskStatus.INTERRUPTED, "invalid_outcome")
                self.registry.transition(task_id, {TaskStatus.RUNNING, TaskStatus.CANCELLATION_REQUESTED},
                                         outcome.status, diagnostic_code=outcome.diagnostic_code)
                self._signals.pop(task_id, None)
            except Exception:
                if task_id is not None:
                    try:
                        self.registry.transition(task_id, {TaskStatus.RUNNING, TaskStatus.CANCELLATION_REQUESTED},
                                                 TaskStatus.INTERRUPTED, diagnostic_code="executor_exception")
                    except Exception:
                        pass
                    self._signals.pop(task_id, None)
            finally:
                self._queue.task_done()

    async def shutdown(self) -> None:
        if self._shutdown_task is None:
            self._closing = True
            self._shutdown_task = asyncio.create_task(self._finish_shutdown())
        await asyncio.shield(self._shutdown_task)

    async def _finish_shutdown(self) -> None:
        while True:
            try:
                task_id = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            try:
                if task_id is not None:
                    self.registry.transition(task_id, {TaskStatus.PENDING}, TaskStatus.CANCELLED,
                                             diagnostic_code="shutdown_cancelled")
                    self._signals.pop(task_id, None)
            finally:
                self._queue.task_done()
        for task_id, signal in list(self._signals.items()):
            self.registry.transition(task_id, {TaskStatus.RUNNING}, TaskStatus.CANCELLATION_REQUESTED)
            signal.set()
        await self._queue.join()
        for _ in self._workers:
            await self._queue.put(None)
        await asyncio.gather(*self._workers)
