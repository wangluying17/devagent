import asyncio
import threading
from collections import Counter
from uuid import uuid4

import pytest

from devagent.service.executor import ExecutionOutcome, SimulatedTaskExecutor
from devagent.service.manager import (
    TaskConflictError,
    TaskManager,
    TaskNotFoundError,
    TaskQueueFullError,
)
from devagent.service.models import TaskCreate, TaskStatus
from devagent.service.registry import TaskRegistry


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, timeout=8))


async def wait_event(event):
    assert await asyncio.wait_for(asyncio.to_thread(event.wait, 3), 4)


async def wait_status(manager, task_id, *statuses):
    async def poll():
        while True:
            summary = manager.get(task_id)
            if summary.status in statuses:
                return summary
            await asyncio.sleep(0.001)
    return await asyncio.wait_for(poll(), 3)


def request():
    return TaskCreate(task="synthetic task", editable_files=["sample.py"])


async def submit(manager, path):
    return await manager.submit(request(), path, ("sample.py",))


def test_pending_running_completed_and_unique_execution(tmp_path):
    class Executor:
        def __init__(self):
            self.started = threading.Event()
            self.release = threading.Event()
            self.calls = Counter()

        def execute(self, record, cancel_event):
            self.calls[record.summary.task_id] += 1
            self.started.set()
            assert self.release.wait(3)
            return ExecutionOutcome(TaskStatus.COMPLETED)

    async def scenario():
        executor = Executor()
        manager = TaskManager(TaskRegistry(), executor, max_concurrency=1)
        await manager.start()
        try:
            task = await submit(manager, tmp_path)
            await wait_event(executor.started)
            assert manager.get(task.task_id).status == TaskStatus.RUNNING
            executor.release.set()
            result = await wait_status(manager, task.task_id, TaskStatus.COMPLETED)
            assert result.started_at is not None and result.finished_at is not None
            assert executor.calls == {task.task_id: 1}
            with pytest.raises(TaskConflictError):
                await manager.cancel(task.task_id)
        finally:
            executor.release.set()
            await manager.shutdown()
    run(scenario())


def test_failure_exception_and_worker_continues(tmp_path):
    class Executor:
        def __init__(self):
            self.count = 0
        def execute(self, record, cancel_event):
            self.count += 1
            if self.count == 1:
                return ExecutionOutcome(TaskStatus.FAILED)
            if self.count == 2:
                raise RuntimeError("private secret text")
            return ExecutionOutcome(TaskStatus.COMPLETED)

    async def scenario():
        manager = TaskManager(TaskRegistry(), Executor(), max_concurrency=1)
        await manager.start()
        try:
            first = await submit(manager, tmp_path)
            await wait_status(manager, first.task_id, TaskStatus.FAILED)
            second = await submit(manager, tmp_path)
            failed = await wait_status(manager, second.task_id, TaskStatus.INTERRUPTED)
            assert "private secret text" not in failed.model_dump_json()
            third = await submit(manager, tmp_path)
            await wait_status(manager, third.task_id, TaskStatus.COMPLETED)
        finally:
            await manager.shutdown()
    run(scenario())


@pytest.mark.parametrize("outcome", [None, "completed", ExecutionOutcome(TaskStatus.CANCELLED)])
def test_unconfirmed_or_invalid_outcome_is_interrupted(tmp_path, outcome):
    class Executor:
        def execute(self, record, cancel_event):
            return outcome

    async def scenario():
        manager = TaskManager(TaskRegistry(), Executor())
        await manager.start()
        try:
            task = await submit(manager, tmp_path)
            await wait_status(manager, task.task_id, TaskStatus.INTERRUPTED)
        finally:
            await manager.shutdown()
    run(scenario())


def test_queue_capacity_pending_cancel_and_duplicate_cancel(tmp_path):
    class Executor:
        def __init__(self):
            self.started = threading.Event()
            self.release = threading.Event()
            self.calls = []
        def execute(self, record, cancel_event):
            self.calls.append(record.summary.task_id)
            self.started.set()
            assert self.release.wait(3)
            return ExecutionOutcome(TaskStatus.COMPLETED)

    async def scenario():
        executor = Executor()
        registry = TaskRegistry()
        manager = TaskManager(registry, executor, max_concurrency=1, queue_capacity=1)
        await manager.start()
        try:
            first = await submit(manager, tmp_path)
            await wait_event(executor.started)
            pending = await submit(manager, tmp_path)
            with pytest.raises(TaskQueueFullError):
                await submit(manager, tmp_path)
            assert len(registry.list_tasks()) == 2
            assert (await manager.cancel(pending.task_id)).status == TaskStatus.CANCELLED
            try:
                assert (await manager.cancel(pending.task_id)).status == TaskStatus.CANCELLED
            except TaskConflictError:
                pass
            with pytest.raises(TaskNotFoundError):
                await manager.cancel(uuid4())
            executor.release.set()
            await wait_status(manager, first.task_id, TaskStatus.COMPLETED)
            await manager.shutdown()
            assert executor.calls == [first.task_id]
        finally:
            executor.release.set()
            await manager.shutdown()
    run(scenario())


@pytest.mark.parametrize("outcome", [TaskStatus.CANCELLED, TaskStatus.COMPLETED])
def test_running_cancel_waits_for_executor_and_preserves_outcome(tmp_path, outcome):
    class Executor:
        def __init__(self):
            self.started = threading.Event()
            self.cancel_seen = threading.Event()
            self.release = threading.Event()
        def execute(self, record, cancel_event):
            self.started.set()
            assert cancel_event.wait(3)
            self.cancel_seen.set()
            assert self.release.wait(3)
            return ExecutionOutcome(outcome)

    async def scenario():
        executor = Executor()
        manager = TaskManager(TaskRegistry(), executor, max_concurrency=1)
        await manager.start()
        try:
            task = await submit(manager, tmp_path)
            await wait_event(executor.started)
            assert (await manager.cancel(task.task_id)).status == TaskStatus.CANCELLATION_REQUESTED
            await wait_event(executor.cancel_seen)
            assert manager.get(task.task_id).status == TaskStatus.CANCELLATION_REQUESTED
            assert (await manager.cancel(task.task_id)).status == TaskStatus.CANCELLATION_REQUESTED
            executor.release.set()
            await wait_status(manager, task.task_id, outcome)
        finally:
            executor.release.set()
            await manager.shutdown()
    run(scenario())


def test_concurrency_limit_and_event_loop_responsive(tmp_path):
    class Executor:
        def __init__(self):
            self.started = threading.Event()
            self.release = threading.Event()
            self.lock = threading.Lock()
            self.active = 0
            self.maximum = 0
            self.calls = []
        def execute(self, record, cancel_event):
            with self.lock:
                self.active += 1
                self.maximum = max(self.maximum, self.active)
                self.calls.append(record.summary.task_id)
                if self.active == 2:
                    self.started.set()
            assert self.release.wait(3)
            with self.lock:
                self.active -= 1
            return ExecutionOutcome(TaskStatus.COMPLETED)

    async def scenario():
        executor = Executor()
        manager = TaskManager(TaskRegistry(), executor, max_concurrency=2)
        await manager.start()
        try:
            tasks = [await submit(manager, tmp_path) for _ in range(5)]
            await wait_event(executor.started)
            assert executor.maximum == 2
            assert sum(manager.get(t.task_id).status == TaskStatus.RUNNING for t in tasks) == 2
            executor.release.set()
            for task in tasks:
                await wait_status(manager, task.task_id, TaskStatus.COMPLETED)
            assert executor.maximum <= 2
            assert len(set(executor.calls)) == len(executor.calls) == 5
        finally:
            executor.release.set()
            await manager.shutdown()
    run(scenario())


def test_shutdown_cancels_pending_and_waits_for_running_confirmation(tmp_path):
    class Executor:
        def __init__(self):
            self.started = threading.Event()
            self.cancel_seen = threading.Event()
            self.release = threading.Event()
            self.calls = []
        def execute(self, record, cancel_event):
            self.calls.append(record.summary.task_id)
            self.started.set()
            assert cancel_event.wait(3)
            self.cancel_seen.set()
            assert self.release.wait(3)
            return ExecutionOutcome(TaskStatus.CANCELLED)

    async def scenario():
        executor = Executor()
        manager = TaskManager(TaskRegistry(), executor, max_concurrency=1)
        await manager.start()
        try:
            running = await submit(manager, tmp_path)
            await wait_event(executor.started)
            queued = await submit(manager, tmp_path)
            shutdown = asyncio.create_task(manager.shutdown())
            await wait_event(executor.cancel_seen)
            assert not shutdown.done()
            assert manager.get(running.task_id).status == TaskStatus.CANCELLATION_REQUESTED
            assert manager.get(queued.task_id).status == TaskStatus.CANCELLED
            executor.release.set()
            await asyncio.wait_for(shutdown, 3)
            assert manager.get(running.task_id).status == TaskStatus.CANCELLED
            assert executor.calls == [running.task_id]
        finally:
            executor.release.set()
            await manager.shutdown()
    run(scenario())


def test_cancelled_shutdown_waiter_does_not_abandon_worker(tmp_path):
    class Executor:
        def __init__(self):
            self.started = threading.Event()
            self.cancel_seen = threading.Event()
            self.release = threading.Event()
        def execute(self, record, cancel_event):
            self.started.set()
            assert cancel_event.wait(3)
            self.cancel_seen.set()
            assert self.release.wait(3)
            return ExecutionOutcome(TaskStatus.CANCELLED)

    async def scenario():
        executor = Executor()
        manager = TaskManager(TaskRegistry(), executor, max_concurrency=1)
        await manager.start()
        try:
            task = await submit(manager, tmp_path)
            await wait_event(executor.started)
            first = asyncio.create_task(manager.shutdown())
            await wait_event(executor.cancel_seen)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            second = asyncio.create_task(manager.shutdown())
            await asyncio.sleep(0)
            assert not second.done()
            assert manager.get(task.task_id).status == TaskStatus.CANCELLATION_REQUESTED
            executor.release.set()
            await asyncio.wait_for(second, 3)
            assert manager.get(task.task_id).status == TaskStatus.CANCELLED
        finally:
            executor.release.set()
            await manager.shutdown()
    run(scenario())


def test_simulated_executor_leaves_workspace_unchanged(tmp_path):
    source = tmp_path / "sample.py"
    source.write_text("value = 1\n", encoding="utf-8")
    before = source.read_bytes()

    async def scenario():
        manager = TaskManager(TaskRegistry(), SimulatedTaskExecutor(), max_concurrency=1)
        await manager.start()
        try:
            task = await submit(manager, tmp_path)
            result = await wait_status(manager, task.task_id, TaskStatus.COMPLETED)
            assert "usage" not in result.model_dump()
        finally:
            await manager.shutdown()
    run(scenario())
    assert source.read_bytes() == before


def test_terminal_task_cannot_return_to_running(tmp_path):
    registry = TaskRegistry()
    summary = registry.create(request(), tmp_path, ("sample.py",))
    cancelled = registry.transition(
        summary.task_id, {TaskStatus.PENDING}, TaskStatus.CANCELLED,
    )
    assert cancelled.status == TaskStatus.CANCELLED
    with pytest.raises(ValueError):
        registry.transition(
            summary.task_id, {TaskStatus.CANCELLED}, TaskStatus.RUNNING,
        )
    assert registry.get(summary.task_id).status == TaskStatus.CANCELLED


def test_submit_and_shutdown_do_not_leave_pending_tasks(tmp_path):
    async def scenario():
        registry = TaskRegistry()
        manager = TaskManager(registry, SimulatedTaskExecutor(), max_concurrency=1)
        await manager.start()
        submitting = asyncio.create_task(submit(manager, tmp_path))
        stopping = asyncio.create_task(manager.shutdown())
        results = await asyncio.gather(submitting, stopping, return_exceptions=True)
        if isinstance(results[0], Exception):
            assert isinstance(results[0], RuntimeError)
        assert results[1] is None
        assert all(item.status not in {TaskStatus.PENDING, TaskStatus.RUNNING, TaskStatus.CANCELLATION_REQUESTED}
                   for item in registry.list_tasks())
    run(scenario())
