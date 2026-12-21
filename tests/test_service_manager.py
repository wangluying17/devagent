import asyncio
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from uuid import uuid4

import pytest
from pydantic import ValidationError

from devagent.service.executor import ExecutionOutcome, SimulatedTaskExecutor, SimulatedApprovalExecutor
from devagent.service.approvals import ApprovalConflict, ApprovalDecision, ApprovalOperation, ApprovalState
from devagent.service.manager import (
    TaskConflictError,
    TaskManager,
    TaskNotFoundError,
    TaskQueueFullError,
    _ApprovalCoordinator,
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


def test_approved_ticket_expiry_is_committed_before_consumption(tmp_path, monkeypatch):
    tick = [100.0]
    monkeypatch.setattr("devagent.service.registry.monotonic", lambda: tick[0])
    registry = TaskRegistry()
    task_id = registry.create(request(), tmp_path, ("sample.py",)).task_id
    registry.transition(task_id, {TaskStatus.PENDING}, TaskStatus.RUNNING)
    ticket = registry.request_approval(task_id, ApprovalOperation.APPLY_PATCH, "a" * 64, "synthetic preview", 5)
    approval_id = ticket.view.approval_id
    decision = ApprovalDecision(decision="approve", operation_digest="a" * 64)
    assert registry.resolve_approval(task_id, approval_id, decision).state is ApprovalState.APPROVED
    tick[0] = 105.0
    assert registry.consume_approval(task_id, approval_id, "a" * 64).state is ApprovalState.EXPIRED
    assert registry.get_approval(task_id, approval_id).state is ApprovalState.EXPIRED
    events = registry.events_after(task_id).events
    assert [(e.event_type.value, e.metadata.approval_state) for e in events[-2:]] == [
        ("approval_resolved", "approved"), ("approval_resolved", "expired")
    ]
    assert registry.resume_after_approval(task_id, approval_id).status is TaskStatus.RUNNING
    with pytest.raises(ApprovalConflict):
        registry.consume_approval(task_id, approval_id, "a" * 64)


def test_resolve_after_expiration_persists_event(tmp_path, monkeypatch):
    tick = [100.0]
    monkeypatch.setattr("devagent.service.registry.monotonic", lambda: tick[0])
    registry = TaskRegistry()
    task_id = registry.create(request(), tmp_path, ("sample.py",)).task_id
    registry.transition(task_id, {TaskStatus.PENDING}, TaskStatus.RUNNING)
    ticket = registry.request_approval(task_id, ApprovalOperation.RUN_TESTS, "b" * 64, "synthetic tests", 1)
    tick[0] = 101.0
    outcome = registry.resolve_approval(task_id, ticket.view.approval_id,
        ApprovalDecision(decision="approve", operation_digest="b" * 64))
    assert outcome.state is ApprovalState.EXPIRED
    assert registry.get_approval(task_id, ticket.view.approval_id).state is ApprovalState.EXPIRED
    assert registry.events_after(task_id).events[-1].metadata.approval_state == "expired"


def test_approval_capacity_and_old_ticket_cannot_resume_new_request(tmp_path):
    registry = TaskRegistry(approval_history_capacity=2)
    task_id = registry.create(request(), tmp_path, ("sample.py",)).task_id
    registry.transition(task_id, {TaskStatus.PENDING}, TaskStatus.RUNNING)
    first = registry.request_approval(task_id, ApprovalOperation.APPLY_PATCH, "a" * 64, "first preview", 5)
    with pytest.raises(ApprovalConflict):
        registry.request_approval(task_id, ApprovalOperation.RUN_TESTS, "b" * 64, "second preview", 5)
    registry.resolve_approval(task_id, first.view.approval_id,
        ApprovalDecision(decision="approve", operation_digest="a" * 64))
    assert registry.consume_approval(task_id, first.view.approval_id, "a" * 64).state is ApprovalState.CONSUMED
    with pytest.raises(ApprovalConflict):
        registry.consume_approval(task_id, first.view.approval_id, "a" * 64)
    registry.resume_after_approval(task_id, first.view.approval_id)
    second = registry.request_approval(task_id, ApprovalOperation.RUN_TESTS, "b" * 64, "second preview", 5)
    with pytest.raises(ApprovalConflict):
        registry.resume_after_approval(task_id, first.view.approval_id)
    assert registry.get(task_id).status is TaskStatus.WAITING_APPROVAL
    registry.resolve_approval(task_id, second.view.approval_id,
        ApprovalDecision(decision="deny", operation_digest="b" * 64))
    registry.resume_after_approval(task_id, second.view.approval_id)
    with pytest.raises(ApprovalConflict):
        registry.request_approval(task_id, ApprovalOperation.RUN_TESTS, "c" * 64, "third preview", 5)
    assert len(registry.list_approvals(task_id)) == 2


def test_approval_and_cancellation_race_cannot_consume_cancelled_ticket(tmp_path):
    registry = TaskRegistry()
    task_id = registry.create(request(), tmp_path, ("sample.py",)).task_id
    registry.transition(task_id, {TaskStatus.PENDING}, TaskStatus.RUNNING)
    ticket = registry.request_approval(task_id, ApprovalOperation.APPLY_PATCH, "a" * 64, "synthetic preview", 5)
    barrier = threading.Barrier(2)
    def approve():
        barrier.wait(timeout=3)
        try:
            return registry.resolve_approval(task_id, ticket.view.approval_id,
                ApprovalDecision(decision="approve", operation_digest="a" * 64))
        except ApprovalConflict:
            return None
    def cancel():
        barrier.wait(timeout=3)
        return registry.transition(task_id, {TaskStatus.WAITING_APPROVAL}, TaskStatus.CANCELLATION_REQUESTED)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(approve), pool.submit(cancel)]
        for future in futures:
            future.result(timeout=5)
    assert registry.get(task_id).status is TaskStatus.CANCELLATION_REQUESTED
    assert registry.get_approval(task_id, ticket.view.approval_id).state is ApprovalState.CANCELLED
    with pytest.raises(ApprovalConflict):
        registry.consume_approval(task_id, ticket.view.approval_id, "a" * 64)


def test_oversized_preview_does_not_create_partial_approval(tmp_path):
    registry = TaskRegistry()
    task_id = registry.create(request(), tmp_path, ("sample.py",)).task_id
    registry.transition(task_id, {TaskStatus.PENDING}, TaskStatus.RUNNING)
    before = registry.events_after(task_id)
    with pytest.raises(ValidationError):
        registry.request_approval(task_id, ApprovalOperation.APPLY_PATCH, "a" * 64, "x" * 8193, 5)
    assert registry.list_approvals(task_id) == ()
    assert registry.get(task_id).status is TaskStatus.RUNNING
    assert registry.events_after(task_id) == before


def test_consumed_approval_delivered_when_cancellation_races_resume(tmp_path, monkeypatch):
    registry = TaskRegistry()
    task_id = registry.create(request(), tmp_path, ("sample.py",)).task_id
    registry.transition(task_id, {TaskStatus.PENDING}, TaskStatus.RUNNING)
    coordinator = _ApprovalCoordinator(registry, 5)
    cancellation = threading.Event()
    requested = threading.Event()
    actual_request = registry.request_approval
    actual_resume = registry.resume_after_approval

    def request_and_signal(*args):
        ticket = actual_request(*args)
        requested.set()
        return ticket

    def cancel_before_resume(task, approval):
        registry.transition(task, {TaskStatus.WAITING_APPROVAL}, TaskStatus.CANCELLATION_REQUESTED)
        cancellation.set()
        return actual_resume(task, approval)

    monkeypatch.setattr(registry, "request_approval", request_and_signal)
    monkeypatch.setattr(registry, "resume_after_approval", cancel_before_resume)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(coordinator.request, task_id, ApprovalOperation.APPLY_PATCH,
                             "a" * 64, "synthetic preview", cancellation)
        assert requested.wait(3)
        approval = registry.list_approvals(task_id)[0]
        registry.resolve_approval(task_id, approval.approval_id,
            ApprovalDecision(decision="approve", operation_digest="a" * 64))
        assert future.result(timeout=5) is ApprovalState.CONSUMED
    assert registry.get_approval(task_id, approval.approval_id).state is ApprovalState.CONSUMED
    assert registry.get(task_id).status is TaskStatus.CANCELLATION_REQUESTED


def test_executor_ending_with_pending_approval_is_interrupted(tmp_path):
    class InvalidExecutor:
        def execute_with_approval(self, record, cancellation, coordinator):
            coordinator.registry.request_approval(record.summary.task_id, ApprovalOperation.APPLY_PATCH,
                                                  "a" * 64, "synthetic preview", 5)
            return ExecutionOutcome(TaskStatus.COMPLETED)

    async def scenario():
        registry = TaskRegistry()
        manager = TaskManager(registry, InvalidExecutor())
        await manager.start()
        try:
            task = await submit(manager, tmp_path)
            await wait_status(manager, task.task_id, TaskStatus.INTERRUPTED)
            assert registry.list_approvals(task.task_id)[0].state is ApprovalState.CANCELLED
        finally:
            await manager.shutdown()
    run(scenario())


def test_exception_after_cancellation_is_interrupted(tmp_path):
    class Executor:
        def __init__(self):
            self.started = threading.Event()
        def execute(self, record, cancellation):
            self.started.set()
            assert cancellation.wait(3)
            raise RuntimeError("private exception")

    async def scenario():
        executor = Executor()
        manager = TaskManager(TaskRegistry(), executor)
        await manager.start()
        try:
            task = await submit(manager, tmp_path)
            await wait_event(executor.started)
            await manager.cancel(task.task_id)
            result = await wait_status(manager, task.task_id, TaskStatus.INTERRUPTED)
            assert "private exception" not in result.model_dump_json()
        finally:
            await manager.shutdown()
    run(scenario())


def test_waiting_approval_keeps_worker_slot(tmp_path):
    async def scenario():
        registry = TaskRegistry()
        manager = TaskManager(registry, SimulatedApprovalExecutor(), max_concurrency=1)
        await manager.start()
        try:
            first = await submit(manager, tmp_path)
            await wait_status(manager, first.task_id, TaskStatus.WAITING_APPROVAL)
            second = await submit(manager, tmp_path)
            assert manager.get(second.task_id).status is TaskStatus.PENDING
            ticket = registry.list_approvals(first.task_id)[0]
            registry.resolve_approval(first.task_id, ticket.approval_id,
                ApprovalDecision(decision="deny", operation_digest=ticket.operation_digest))
            await wait_status(manager, first.task_id, TaskStatus.FAILED)
            await wait_status(manager, second.task_id, TaskStatus.WAITING_APPROVAL)
            await manager.cancel(second.task_id)
            await wait_status(manager, second.task_id, TaskStatus.CANCELLED)
        finally:
            await manager.shutdown()
    run(scenario())


def test_runtime_operation_start_is_atomic_with_cancellation(tmp_path):
    registry = TaskRegistry()
    task_id = registry.create(request(), tmp_path, ("sample.py",)).task_id
    registry.transition(task_id, {TaskStatus.PENDING}, TaskStatus.RUNNING)
    token = registry.begin_runtime_operation(task_id, "tool", "run_tests")
    assert token is not None
    registry.transition(task_id, {TaskStatus.RUNNING}, TaskStatus.CANCELLATION_REQUESTED)
    assert registry.begin_runtime_operation(task_id, "model") is None
    registry.end_runtime_operation(task_id, token, True)
    snapshot = registry.events_after(task_id)
    assert [event.event_type.value for event in snapshot.events] == [
        "task_created", "task_started", "tool_call_started",
        "task_cancellation_requested", "tool_call_completed",
    ]
    assert snapshot.events[-1].status is TaskStatus.CANCELLATION_REQUESTED


def test_runtime_summary_nested_data_cannot_mutate_registry(tmp_path):
    registry = TaskRegistry()
    task_id = registry.create(request(), tmp_path, ("sample.py",)).task_id
    registry.transition(task_id, {TaskStatus.PENDING}, TaskStatus.RUNNING)
    summary = {
        "repair_status": "baseline_unusable", "repair_verified": False,
        "model_attempts": 0, "applied_patches": 0, "write_attempted": False,
        "baseline": {"status": "failed", "total_cases": 1,
                     "outcomes": {"failed": 1}, "success": False},
        "latest": None, "comparison": None,
        "api_usage": {"attempted": 0, "complete": 0,
                      "known_prompt_tokens": None, "known_completion_tokens": None,
                      "known_total_tokens": None, "actual_prompt_tokens": None,
                      "actual_completion_tokens": None, "actual_total_tokens": None},
    }
    committed = registry.transition(task_id, {TaskStatus.RUNNING}, TaskStatus.FAILED,
                                    runtime_summary=summary)
    for copy in (committed, registry.get(task_id), registry.list_tasks()[0],
                 registry.get_record(task_id).summary):
        copy.runtime_summary.baseline.outcomes.clear()
        assert len(registry.get(task_id).runtime_summary.baseline.outcomes) == 1


def test_runtime_verified_summary_rejects_inconsistent_test_evidence():
    from devagent.service.models import RuntimeSummary

    valid = {
        "repair_status": "verified", "repair_verified": True,
        "model_attempts": 1, "applied_patches": 1, "write_attempted": True,
        "baseline": {"status": "failed", "total_cases": 1, "outcomes": {"failed": 1}, "success": False},
        "latest": {"status": "passed", "total_cases": 1, "outcomes": {"passed": 1}, "success": True},
        "comparison": {"fixed": 1, "regressed": 0, "removed": 0, "added": 0, "same_image": True},
        "api_usage": {"attempted": 1, "complete": 0,
                      "known_prompt_tokens": None, "known_completion_tokens": None,
                      "known_total_tokens": None, "actual_prompt_tokens": None,
                      "actual_completion_tokens": None, "actual_total_tokens": None},
    }
    assert RuntimeSummary.model_validate(valid).repair_verified is True
    for change in (
        lambda value: value["latest"].update(status="failed"),
        lambda value: value["latest"].update(total_cases=0, outcomes={}),
        lambda value: value["baseline"].update(status="passed"),
        lambda value: value["comparison"].update(fixed=0),
        lambda value: value["comparison"].update(regressed=1),
        lambda value: value["comparison"].update(same_image=False),
    ):
        invalid = deepcopy(valid)
        change(invalid)
        with pytest.raises(ValidationError):
            RuntimeSummary.model_validate(invalid)


def test_runtime_patch_preview_is_complete_and_conservatively_rejects_sensitive_data(tmp_path):
    from devagent.service.executor import _safe_preview

    safe = "--- a/sample.py\n+++ b/sample.py\n@@ -1 +1 @@\n-    return a - b\n+    return a + b\n"
    assert _safe_preview(safe, tmp_path) == safe
    unsafe = [
        safe + "+password = 123\n",
        safe + "+value = 'synthetic secret'\n",
        safe + "+value = 1 # private note\n",
        safe + "+path = " + str(tmp_path) + "\n",
        safe + "+value = sk-abcdefghijklmnop\n",
    ]
    for preview in unsafe:
        with pytest.raises(ValueError):
            _safe_preview(preview, tmp_path)
