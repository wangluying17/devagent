import asyncio
import json
import threading
from time import monotonic, sleep
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from devagent.service.api import create_app
from devagent.service.approvals import ApprovalDecision, ApprovalOperation
from devagent.service.events import EventStream, EventStreamingResponse
from devagent.service.executor import ExecutionOutcome, SimulatedTaskExecutor
from devagent.service.models import EventMetadata, TaskCreate, TaskEvent, TaskEventType, TaskStatus
from devagent.service.registry import TaskRegistry


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "code.py").write_text("private_source = 1\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def task_request():
    return TaskCreate(task="private task\nwith a secret", editable_files=["code.py"])


def create(registry, workspace, task_request):
    return registry.create(task_request, workspace, ("code.py",)).task_id


def advance(registry, task_id, state, target):
    return registry.transition(task_id, {state}, target)


def frames(text):
    result = []
    for block in text.strip().split("\n\n"):
        if not block or block.startswith(":"):
            continue
        values = dict(line.split(": ", 1) for line in block.splitlines())
        values["data"] = json.loads(values["data"])
        result.append(values)
    return result


def test_event_creation_and_isolation(workspace, task_request):
    registry = TaskRegistry()
    first = create(registry, workspace, task_request)
    second = create(registry, workspace, task_request)
    for task_id in (first, second):
        snapshot = registry.events_after(task_id)
        assert snapshot.latest_sequence == snapshot.earliest_sequence == 1
        assert len(snapshot.events) == 1
        event = snapshot.events[0]
        assert event.sequence == 1 and event.event_type.value == "task_created"
        assert event.timestamp.utcoffset().total_seconds() == 0
        assert event.status == TaskStatus.PENDING
        assert "private task" not in event.model_dump_json()
        assert str(workspace) not in event.model_dump_json()
        assert "private_source" not in event.model_dump_json()


@pytest.mark.parametrize("target,event", [
    (TaskStatus.COMPLETED, "task_completed"),
    (TaskStatus.FAILED, "task_failed"),
    (TaskStatus.INTERRUPTED, "task_interrupted"),
])
def test_terminal_events_follow_committed_status(workspace, task_request, target, event):
    registry = TaskRegistry()
    task_id = create(registry, workspace, task_request)
    advance(registry, task_id, TaskStatus.PENDING, TaskStatus.RUNNING)
    advance(registry, task_id, TaskStatus.RUNNING, target)
    snap = registry.events_after(task_id)
    assert [x.sequence for x in snap.events] == [1, 2, 3]
    assert [x.event_type.value for x in snap.events] == ["task_created", "task_started", event]
    assert snap.status == target


def test_cancellation_and_illegal_transition_do_not_duplicate(workspace, task_request):
    registry = TaskRegistry()
    task_id = create(registry, workspace, task_request)
    advance(registry, task_id, TaskStatus.PENDING, TaskStatus.RUNNING)
    advance(registry, task_id, TaskStatus.RUNNING, TaskStatus.CANCELLATION_REQUESTED)
    assert advance(registry, task_id, TaskStatus.RUNNING, TaskStatus.CANCELLATION_REQUESTED) is None
    advance(registry, task_id, TaskStatus.CANCELLATION_REQUESTED, TaskStatus.CANCELLED)
    with pytest.raises(ValueError):
        advance(registry, task_id, TaskStatus.CANCELLED, TaskStatus.RUNNING)
    assert [x.event_type.value for x in registry.events_after(task_id).events] == [
        "task_created", "task_started", "task_cancellation_requested", "task_cancelled"
    ]


def test_event_models_are_immutable_and_reject_unsafe_data():
    with pytest.raises(ValidationError):
        EventMetadata(diagnostic_code="sensitive\ndata: injected")
    with pytest.raises(ValidationError):
        TaskEvent(task_id=uuid4(), sequence=1, event_type=TaskEventType.TASK_CREATED,
                  timestamp=datetime.now(timezone.utc), status=TaskStatus.RUNNING)
    event = TaskEvent(task_id=uuid4(), sequence=1, event_type=TaskEventType.TASK_CREATED,
                      timestamp=datetime.now(timezone.utc), status=TaskStatus.PENDING)
    with pytest.raises(ValidationError):
        event.metadata.diagnostic_code = "simulated"


@pytest.mark.parametrize("settings", [
    {"event_history_capacity": 0}, {"event_history_capacity": True},
    {"max_event_connections": 0}, {"max_event_connections": 1001},
    {"heartbeat_interval": 0}, {"heartbeat_interval": float("inf")},
])
def test_invalid_stream_configuration_rejected(workspace, settings):
    with pytest.raises(ValueError):
        create_app(workspace, **settings)


def test_concurrent_compare_and_set_produces_single_event(workspace, task_request):
    registry = TaskRegistry()
    task_id = create(registry, workspace, task_request)
    def claim(_):
        return advance(registry, task_id, TaskStatus.PENDING, TaskStatus.RUNNING)
    with ThreadPoolExecutor(max_workers=12) as executor:
        results = list(executor.map(claim, range(50)))
    assert sum(value is not None for value in results) == 1
    assert [event.sequence for event in registry.events_after(task_id).events] == [1, 2]


def test_history_truncates_without_renumbering(workspace, task_request):
    registry = TaskRegistry(event_history_capacity=2)
    task_id = create(registry, workspace, task_request)
    advance(registry, task_id, TaskStatus.PENDING, TaskStatus.RUNNING)
    advance(registry, task_id, TaskStatus.RUNNING, TaskStatus.COMPLETED)
    snapshot = registry.events_after(task_id)
    assert snapshot.earliest_sequence == 2 and snapshot.latest_sequence == 3
    assert [x.sequence for x in snapshot.events] == [2, 3]
    assert [x.sequence for x in registry.events_after(task_id, 2).events] == [3]


def test_http_replay_reconnect_and_frames(workspace):
    app = create_app(workspace)
    with TestClient(app, base_url="http://localhost") as client:
        task = client.post("/api/v1/tasks", json={"task": "private task", "editable_files": ["code.py"]}).json()
        task_id = task["task_id"]
        registry = app.state.task_manager.registry
        from uuid import UUID
        identifier = UUID(task_id)
        advance(registry, identifier, TaskStatus.PENDING, TaskStatus.RUNNING)
        advance(registry, identifier, TaskStatus.RUNNING, TaskStatus.COMPLETED)
        url = f"/api/v1/tasks/{task_id}/events"
        response = client.get(url)
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert "no-cache" in response.headers["cache-control"]
        assert response.headers["x-accel-buffering"] == "no"
        assert response.text.endswith("\n\n")
        events = frames(response.text)
        assert [x["id"] for x in events] == ["1", "2", "3"]
        assert [x["event"] for x in events] == ["task_created", "task_started", "task_completed"]
        assert [x["data"]["sequence"] for x in events] == [1, 2, 3]
        assert "private task" not in response.text and "private_source" not in response.text
        assert str(workspace) not in response.text
        resumed = client.get(url, headers={"Last-Event-ID": "2"})
        assert [x["id"] for x in frames(resumed.text)] == ["3"]
        assert client.get(url, headers={"Last-Event-ID": "3"}).text == ""
        for invalid in ("-1", "abc", "4", "1" * 100):
            assert 400 <= client.get(url, headers={"Last-Event-ID": invalid}).status_code < 500
        assert client.get(f"/api/v1/tasks/{uuid4()}/events").status_code == 404


def test_http_missing_history_returns_conflict(workspace):
    app = create_app(workspace, event_history_capacity=2)
    with TestClient(app, base_url="http://localhost") as client:
        task = client.post("/api/v1/tasks", json={"task": "test", "editable_files": ["code.py"]}).json()
        from uuid import UUID
        task_id = UUID(task["task_id"])
        registry = app.state.task_manager.registry
        advance(registry, task_id, TaskStatus.PENDING, TaskStatus.RUNNING)
        advance(registry, task_id, TaskStatus.RUNNING, TaskStatus.COMPLETED)
        url = f"/api/v1/tasks/{task_id}/events"
        assert client.get(url).status_code == 409
        assert client.get(url, headers={"Last-Event-ID": "0"}).status_code == 409
        response = client.get(url, headers={"Last-Event-ID": "1"})
        assert response.status_code == 200
        assert [x["id"] for x in frames(response.text)] == ["2", "3"]


def test_live_replay_to_updates_and_independent_subscribers(workspace, task_request):
    registry = TaskRegistry()
    task_id = create(registry, workspace, task_request)
    stream = EventStream(registry, poll_interval=0.005, heartbeat_interval=1)

    async def scenario():
        first = stream.stream(task_id, 0, stream.acquire())
        second = stream.stream(task_id, 0, stream.acquire())
        try:
            assert frames(await asyncio.wait_for(anext(first), 1))[0]["id"] == "1"
            assert frames(await asyncio.wait_for(anext(second), 1))[0]["id"] == "1"
            advance(registry, task_id, TaskStatus.PENDING, TaskStatus.RUNNING)
            advance(registry, task_id, TaskStatus.RUNNING, TaskStatus.COMPLETED)
            for subscriber in (first, second):
                assert frames(await asyncio.wait_for(anext(subscriber), 1))[0]["id"] == "2"
                assert frames(await asyncio.wait_for(anext(subscriber), 1))[0]["id"] == "3"
                with pytest.raises(StopAsyncIteration):
                    await asyncio.wait_for(anext(subscriber), 1)
            assert stream.active_connections == 0
        finally:
            await first.aclose()
            await second.aclose()
    asyncio.run(asyncio.wait_for(scenario(), 3))


def test_heartbeat_and_disconnect_do_not_cancel_task(workspace, task_request):
    registry = TaskRegistry()
    task_id = create(registry, workspace, task_request)
    stream = EventStream(registry, poll_interval=0.005, heartbeat_interval=0.02)

    async def scenario():
        subscription = stream.stream(task_id, 1, stream.acquire())
        assert await asyncio.wait_for(anext(subscription), 1) == ": heartbeat\n\n"
        await subscription.aclose()
        assert stream.active_connections == 0
        assert registry.get(task_id).status == TaskStatus.PENDING
        advance(registry, task_id, TaskStatus.PENDING, TaskStatus.RUNNING)
        advance(registry, task_id, TaskStatus.RUNNING, TaskStatus.COMPLETED)
        assert registry.get(task_id).status == TaskStatus.COMPLETED
    asyncio.run(asyncio.wait_for(scenario(), 3))


def test_slow_client_gets_reset_without_lifecycle_id(workspace, task_request):
    registry = TaskRegistry(event_history_capacity=2)
    task_id = create(registry, workspace, task_request)
    stream = EventStream(registry, poll_interval=0.005)

    async def scenario():
        subscription = stream.stream(task_id, 0, stream.acquire())
        assert frames(await asyncio.wait_for(anext(subscription), 1))[0]["id"] == "1"
        advance(registry, task_id, TaskStatus.PENDING, TaskStatus.RUNNING)
        advance(registry, task_id, TaskStatus.RUNNING, TaskStatus.CANCELLATION_REQUESTED)
        advance(registry, task_id, TaskStatus.CANCELLATION_REQUESTED, TaskStatus.CANCELLED)
        reset = await asyncio.wait_for(anext(subscription), 1)
        assert reset.startswith("event: stream_reset\n") and "id:" not in reset
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(subscription), 1)
        assert stream.active_connections == 0
    asyncio.run(asyncio.wait_for(scenario(), 3))


def test_connection_capacity_and_cancelled_wait_release(workspace):
    app = create_app(workspace, max_event_connections=1)
    with TestClient(app, base_url="http://localhost") as client:
        task = client.post("/api/v1/tasks", json={"task": "test", "editable_files": ["code.py"]}).json()
        stream = app.state.event_stream
        lease = stream.acquire()
        assert lease is not None
        try:
            assert client.get(f"/api/v1/tasks/{task['task_id']}/events").status_code == 503
        finally:
            lease.release()
        assert stream.active_connections == 0

        async def scenario():
            from uuid import UUID
            subscription = stream.stream(UUID(task["task_id"]), 1, stream.acquire())
            pending = asyncio.create_task(anext(subscription))
            await asyncio.sleep(0)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert stream.active_connections == 0
            assert client.get(f"/api/v1/tasks/{task['task_id']}").json()["status"] == "pending"
        asyncio.run(asyncio.wait_for(scenario(), 3))


def test_connection_released_if_response_cannot_start(workspace, task_request):
    registry = TaskRegistry()
    task_id = create(registry, workspace, task_request)
    stream = EventStream(registry, max_connections=1)

    async def scenario():
        lease = stream.acquire()
        response = EventStreamingResponse(stream.stream(task_id, 0, lease), lease)
        async def receive():
            return {"type": "http.disconnect"}
        async def send(message):
            raise RuntimeError("disconnected before response start")
        with pytest.raises(RuntimeError):
            await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
        assert stream.active_connections == 0
    asyncio.run(asyncio.wait_for(scenario(), 3))


def test_simulated_task_stream_and_multiple_http_clients(workspace):
    app = create_app(workspace, executor=SimulatedTaskExecutor(duration=0.02))
    with TestClient(app, base_url="http://localhost") as client:
        created = client.post("/api/v1/tasks", json={"task": "test", "editable_files": ["code.py"]}).json()
        url = f"/api/v1/tasks/{created['task_id']}"
        deadline = monotonic() + 3
        while client.get(url).json()["status"] != "completed":
            assert monotonic() < deadline
            sleep(0.005)
        first = client.get(url + "/events")
        second = client.get(url + "/events")
        assert first.status_code == second.status_code == 200
        assert [e["event"] for e in frames(first.text)] == [
            "task_created", "task_started", "task_completed"
        ]
        assert frames(first.text) == frames(second.text)
        assert app.state.event_stream.active_connections == 0


def test_disconnecting_stream_does_not_cancel_real_running_task(workspace):
    started = threading.Event()
    release = threading.Event()
    class Executor:
        def execute(self, record, cancellation):
            started.set()
            assert release.wait(3)
            assert not cancellation.is_set()
            return ExecutionOutcome(TaskStatus.COMPLETED)

    app = create_app(workspace, executor=Executor())
    with TestClient(app, base_url="http://localhost") as client:
        try:
            created = client.post("/api/v1/tasks", json={"task": "test", "editable_files": ["code.py"]}).json()
            assert started.wait(2)
            from uuid import UUID
            stream = app.state.event_stream
            async def scenario():
                subscriber = stream.stream(UUID(created["task_id"]), 0, stream.acquire())
                assert frames(await asyncio.wait_for(anext(subscriber), 1))[0]["id"] == "1"
                await subscriber.aclose()
                assert stream.active_connections == 0
            asyncio.run(asyncio.wait_for(scenario(), 2))
            assert client.get(f"/api/v1/tasks/{created['task_id']}").json()["status"] == "running"
            release.set()
            deadline = monotonic() + 3
            while client.get(f"/api/v1/tasks/{created['task_id']}").json()["status"] != "completed":
                assert monotonic() < deadline
                sleep(0.005)
        finally:
            release.set()


def test_approval_events_are_ordered_and_never_include_preview(workspace, task_request):
    registry = TaskRegistry()
    task_id = create(registry, workspace, task_request)
    advance(registry, task_id, TaskStatus.PENDING, TaskStatus.RUNNING)
    preview = "sensitive synthetic patch preview"
    ticket = registry.request_approval(task_id, ApprovalOperation.APPLY_PATCH, "a" * 64, preview, 5)
    approval_id = ticket.view.approval_id
    registry.resolve_approval(task_id, approval_id,
        ApprovalDecision(decision="approve", operation_digest="a" * 64))
    registry.consume_approval(task_id, approval_id, "a" * 64)
    registry.resume_after_approval(task_id, approval_id)
    advance(registry, task_id, TaskStatus.RUNNING, TaskStatus.COMPLETED)
    events = registry.events_after(task_id).events
    assert [event.sequence for event in events] == list(range(1, 8))
    assert [event.event_type.value for event in events] == [
        "task_created", "task_started", "approval_requested", "approval_resolved",
        "approval_consumed", "task_resumed", "task_completed",
    ]
    assert [events[i].metadata.approval_state for i in (2, 3, 4)] == ["pending", "approved", "consumed"]
    assert all(preview not in event.model_dump_json() for event in events)
    assert all(str(workspace) not in event.model_dump_json() for event in events)
