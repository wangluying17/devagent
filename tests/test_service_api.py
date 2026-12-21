from uuid import uuid4
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from devagent.service.api import create_app, create_approval_demo_app
from devagent.service.executor import ExecutionOutcome, SimulatedTaskExecutor, SimulatedApprovalExecutor
from devagent.service.models import TaskStatus


@pytest.fixture
def workspace(tmp_path):

    root = tmp_path / "workspace"
    root.mkdir()

    source = root / "calculator.py"

    source.write_text(
        "def add(a, b):\n"
        "    return a - b\n",
        encoding="utf-8",
    )

    return root


@pytest.fixture
def client(workspace):

    app = create_app(workspace)

    with TestClient(
        app,
        base_url="http://localhost",
    ) as test_client:

        yield test_client


@pytest.fixture
def payload():

    return {
        "task": "Fix the addition bug",
        "workspace": ".",
        "editable_files": ["calculator.py"],
        "strategy": "multi",
        "max_attempts": 3,
    }


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ok",
        "execution_enabled": False,
        "execution_mode": "disabled",
    }


def test_create_task(client, payload):

    response = client.post(
        "/api/v1/tasks",
        json=payload,
    )

    assert response.status_code == 201

    result = response.json()

    assert result["status"] == "pending"
    assert result["strategy"] == "multi"
    assert result["model_call_limit"] == 10
    assert result["task_id"]
    assert result["created_at"]

    assert "task" not in result
    assert "workspace" not in result


def test_list_and_get_task(client, payload):

    created = client.post(
        "/api/v1/tasks",
        json=payload,
    ).json()

    task_id = created["task_id"]

    response = client.get(
        f"/api/v1/tasks/{task_id}"
    )

    assert response.status_code == 200
    assert response.json() == created

    response = client.get("/api/v1/tasks")

    assert response.status_code == 200
    assert response.json() == [created]


def test_empty_task_list(client):

    response = client.get("/api/v1/tasks")

    assert response.status_code == 200
    assert response.json() == []


def test_unknown_task(client):

    response = client.get(
        f"/api/v1/tasks/{uuid4()}"
    )

    assert response.status_code == 404

    response = client.post(
        f"/api/v1/tasks/{uuid4()}/cancel"
    )

    assert response.status_code == 404


def test_disabled_task_can_be_cancelled(client, payload):
    created = client.post("/api/v1/tasks", json=payload).json()
    url = f"/api/v1/tasks/{created['task_id']}"

    cancelled = client.post(f"{url}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"
    assert cancelled.json()["finished_at"]
    assert client.get(url).json()["status"] == "cancelled"
    assert client.post(f"{url}/cancel").status_code == 409


def test_invalid_task_id(client):

    response = client.get(
        "/api/v1/tasks/invalid-id"
    )

    assert response.status_code == 422


def test_single_strategy(client, payload):

    payload["strategy"] = "single"

    response = client.post(
        "/api/v1/tasks",
        json=payload,
    )

    assert response.status_code == 201

    assert (
        response.json()["model_call_limit"] == 3
    )


def test_explicit_multi_budget(client, payload):

    payload["max_model_calls"] = 4

    response = client.post(
        "/api/v1/tasks",
        json=payload,
    )

    assert response.status_code == 201

    assert (
        response.json()["model_call_limit"] == 4
    )


@pytest.mark.parametrize(
    "updates",
    [
        {"task": ""},
        {"task": "   "},
        {"strategy": "unknown"},
        {"max_model_calls": 0},
        {"max_model_calls": 17},
        {"max_attempts": 0},
        {"max_attempts": 6},
        {"max_attempts": True},
        {"editable_files": []},
        {
            "editable_files": [
                "calculator.py",
                "calculator.py",
            ]
        },
        {"unknown_field": True},
        {
            "strategy": "single",
            "max_model_calls": 4,
        },
    ],
)
def test_invalid_request(
    client,
    payload,
    updates,
):

    payload.update(updates)

    response = client.post(
        "/api/v1/tasks",
        json=payload,
    )

    assert response.status_code == 422

    assert response.json() == {
        "detail": "invalid request"
    }


@pytest.mark.parametrize(
    "updates",
    [
        {"workspace": ".."},
        {"workspace": "/tmp"},
        {"workspace": "missing-directory"},
        {"editable_files": ["../outside.py"]},
        {"editable_files": ["/tmp/outside.py"]},
        {"editable_files": ["missing.py"]},
    ],
)
def test_invalid_workspace_or_file(
    client,
    payload,
    updates,
):

    payload.update(updates)

    response = client.post(
        "/api/v1/tasks",
        json=payload,
    )

    assert response.status_code == 422

    assert client.get(
        "/api/v1/tasks"
    ).json() == []


def test_workspace_symlink_escape(
    client,
    workspace,
    payload,
    tmp_path,
):

    outside = tmp_path / "outside"
    outside.mkdir()

    (workspace / "escape").symlink_to(
        outside,
        target_is_directory=True,
    )

    payload["workspace"] = "escape"

    response = client.post(
        "/api/v1/tasks",
        json=payload,
    )

    assert response.status_code == 422


def test_editable_symlink_escape(
    client,
    workspace,
    payload,
    tmp_path,
):

    outside = tmp_path / "outside.py"
    outside.write_text("value = 1\n")

    (workspace / "escape.py").symlink_to(
        outside
    )

    payload["editable_files"] = ["escape.py"]

    response = client.post(
        "/api/v1/tasks",
        json=payload,
    )

    assert response.status_code == 422


def test_registry_capacity(
    workspace,
    payload,
):

    app = create_app(
        workspace,
        max_tasks=1,
    )

    with TestClient(
        app,
        base_url="http://localhost",
    ) as client:

        first = client.post(
            "/api/v1/tasks",
            json=payload,
        )

        second = client.post(
            "/api/v1/tasks",
            json=payload,
        )

        assert first.status_code == 201
        assert second.status_code == 503

        assert len(
            client.get("/api/v1/tasks").json()
        ) == 1


def test_untrusted_host(client):

    response = client.get(
        "/health",
        headers={"Host": "untrusted.example"},
    )

    assert response.status_code == 400


@pytest.mark.parametrize(
    "settings",
    [
        {"max_concurrency": 0},
        {"max_concurrency": 33},
        {"max_concurrency": True},
        {"queue_capacity": 0},
        {"queue_capacity": 1001},
        {"queue_capacity": True},
    ],
)
def test_invalid_manager_configuration(workspace, settings):
    with pytest.raises(ValueError):
        create_app(workspace, **settings)


def test_create_task_does_not_modify_source(
    client,
    workspace,
    payload,
):

    source = workspace / "calculator.py"

    original = source.read_bytes()

    response = client.post(
        "/api/v1/tasks",
        json=payload,
    )

    assert response.status_code == 201

    assert source.read_bytes() == original


def wait_for_status(client, task_id, expected, timeout=5):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        summary = client.get(f"/api/v1/tasks/{task_id}").json()
        if summary["status"] == expected:
            return summary
        sleep(0.01)
    pytest.fail(f"task did not reach {expected}")


def test_simulated_execution_reports_mode_and_preserves_workspace(workspace, payload):
    original = (workspace / "calculator.py").read_bytes()
    app = create_app(workspace, executor=SimulatedTaskExecutor())
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/health").json() == {
            "status": "ok", "execution_enabled": True, "execution_mode": "simulated"
        }
        response = client.post("/api/v1/tasks", json=payload)
        assert response.status_code == 201
        result = wait_for_status(client, response.json()["task_id"], "completed")
        assert result["started_at"] and result["finished_at"]
        assert "task" not in result and "workspace" not in result
    assert (workspace / "calculator.py").read_bytes() == original


def test_queue_capacity_and_cancellation_contract(workspace, payload):
    started = Event()
    release = Event()
    calls = []

    class BlockingExecutor:
        def execute(self, record, cancellation):
            calls.append(record.summary.task_id)
            started.set()
            if not release.wait(5):
                raise RuntimeError("test timeout")
            return ExecutionOutcome(
                TaskStatus.CANCELLED if cancellation.is_set() else TaskStatus.COMPLETED
            )

    app = create_app(workspace, executor=BlockingExecutor(), max_concurrency=1, queue_capacity=1)
    with TestClient(app, base_url="http://localhost") as client:
        try:
            first = client.post("/api/v1/tasks", json=payload)
            assert first.status_code == 201 and started.wait(5)
            first_id = first.json()["task_id"]
            second = client.post("/api/v1/tasks", json=payload)
            assert second.status_code == 201
            second_id = second.json()["task_id"]
            assert client.post("/api/v1/tasks", json=payload).status_code == 503
            assert len(client.get("/api/v1/tasks").json()) == 2

            assert client.post(f"/api/v1/tasks/{second_id}/cancel").json()["status"] == "cancelled"
            requested = client.post(f"/api/v1/tasks/{first_id}/cancel")
            assert requested.status_code == 200
            assert requested.json()["status"] == "cancellation_requested"
            assert client.post(f"/api/v1/tasks/{first_id}/cancel").json()["status"] == "cancellation_requested"
            assert client.get(f"/api/v1/tasks/{first_id}").json()["status"] == "cancellation_requested"
            release.set()
            wait_for_status(client, first_id, "cancelled")
            assert client.post(f"/api/v1/tasks/{first_id}/cancel").status_code == 409
            assert len(calls) == 1
        finally:
            release.set()


def wait_for_pending_approval(client, task_id, *, exclude=(), timeout=5):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        response = client.get(f"/api/v1/tasks/{task_id}/approvals")
        assert response.status_code == 200
        for item in response.json():
            if item["state"] == "pending" and item["approval_id"] not in exclude:
                return item
        sleep(0.01)
    pytest.fail("approval did not become pending")


def test_simulated_two_approval_flow_and_safe_events(workspace, payload):
    original = (workspace / "calculator.py").read_bytes()
    app = create_app(workspace, executor=SimulatedApprovalExecutor())
    with TestClient(app, base_url="http://localhost") as client:
        response = client.post("/api/v1/tasks", json=payload)
        assert response.status_code == 201
        task_id = response.json()["task_id"]
        first = wait_for_pending_approval(client, task_id)
        assert client.get(f"/api/v1/tasks/{task_id}").json()["status"] == "waiting_approval"
        assert first["operation"] == "apply_patch"
        first_url = f"/api/v1/tasks/{task_id}/approvals/{first['approval_id']}"
        detail = client.get(first_url)
        assert detail.status_code == 200 and detail.json()["preview"] == first["preview"]
        assert str(workspace) not in detail.text
        assert client.post(first_url, json={"decision": "approve", "operation_digest": first["operation_digest"]}).status_code == 200
        second = wait_for_pending_approval(client, task_id, exclude={first["approval_id"]})
        assert second["operation"] == "run_tests"
        assert second["operation_digest"] != first["operation_digest"]
        second_url = f"/api/v1/tasks/{task_id}/approvals/{second['approval_id']}"
        assert client.post(second_url, json={"decision": "approve", "operation_digest": second["operation_digest"]}).status_code == 200
        summary = wait_for_status(client, task_id, "completed")
        assert summary["result_status"] == "completed"
        assert client.post(first_url, json={"decision": "approve", "operation_digest": first["operation_digest"]}).status_code == 409
        stream = client.get(f"/api/v1/tasks/{task_id}/events")
        assert stream.status_code == 200
        text = stream.text
        types = [line.removeprefix("event: ") for line in text.splitlines() if line.startswith("event: ")]
        assert types == ["task_created", "task_started", "approval_requested", "approval_resolved",
                         "approval_consumed", "task_resumed", "approval_requested", "approval_resolved",
                         "approval_consumed", "task_resumed", "task_completed"]
        assert first["preview"] not in text and second["preview"] not in text
        assert payload["task"] not in text and str(workspace) not in text
    assert (workspace / "calculator.py").read_bytes() == original


def test_approval_api_validation_denial_and_origin(workspace, payload):
    app = create_app(workspace, executor=SimulatedApprovalExecutor())
    with TestClient(app, base_url="http://localhost") as client:
        assert client.post("/api/v1/tasks", json=payload,
                           headers={"Origin": "http://attacker.example"}).status_code == 403
        task_id = client.post("/api/v1/tasks", json=payload).json()["task_id"]
        first = wait_for_pending_approval(client, task_id)
        url = f"/api/v1/tasks/{task_id}/approvals/{first['approval_id']}"
        other_id = client.post("/api/v1/tasks", json=payload).json()["task_id"]
        other = wait_for_pending_approval(client, other_id)
        wrong_task_url = f"/api/v1/tasks/{other_id}/approvals/{first['approval_id']}"
        assert client.get(wrong_task_url).status_code == 404
        assert client.post(wrong_task_url, json={"decision": "approve", "operation_digest": first["operation_digest"]}).status_code == 404
        assert other["operation_digest"] != first["operation_digest"]
        assert client.post(f"/api/v1/tasks/{other_id}/cancel").status_code == 200
        wait_for_status(client, other_id, "cancelled")
        assert client.get(f"/api/v1/tasks/{uuid4()}/approvals/{first['approval_id']}").status_code == 404
        assert client.get(f"/api/v1/tasks/{task_id}/approvals/{uuid4()}").status_code == 404
        assert client.post(url, json={"decision": "approve", "operation_digest": "f" * 64}).status_code == 409
        assert client.post(url, json={"decision": "approve", "operation_digest": "short"}).status_code == 422
        assert client.post(url, content='{"decision":"approve"}',
                           headers={"Content-Type": "text/plain"}).status_code in {415, 422}
        decision = {"decision": "deny", "operation_digest": first["operation_digest"]}
        assert client.post(url, json=decision, headers={"Origin": "http://attacker.example"}).status_code == 403
        assert client.post(f"/api/v1/tasks/{task_id}/cancel", headers={"Origin": "http://localhost:9999"}).status_code == 403
        assert client.get(url).json()["state"] == "pending"
        assert client.post(url, json=decision, headers={"Origin": "http://localhost"}).status_code == 200
        assert client.post(url, json=decision).status_code == 409
        wait_for_status(client, task_id, "failed")


def test_approval_concurrent_decisions_only_one_wins(workspace, payload):
    app = create_app(workspace, executor=SimulatedApprovalExecutor())
    with TestClient(app, base_url="http://localhost") as client:
        task_id = client.post("/api/v1/tasks", json=payload).json()["task_id"]
        first = wait_for_pending_approval(client, task_id)
        url = f"/api/v1/tasks/{task_id}/approvals/{first['approval_id']}"
        barrier = Barrier(2)
        def decide():
            barrier.wait(timeout=3)
            return client.post(url, json={"decision": "approve", "operation_digest": first["operation_digest"]}).status_code
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [pool.submit(decide) for _ in range(2)]
            assert sorted(f.result(timeout=5) for f in results) == [200, 409]
        wait_for_pending_approval(client, task_id, exclude={first["approval_id"]})
        assert client.post(f"/api/v1/tasks/{task_id}/cancel").status_code == 200
        wait_for_status(client, task_id, "cancelled")


def test_approval_timeout_and_waiting_cancellation(workspace, payload):
    app = create_app(workspace, executor=SimulatedApprovalExecutor(), approval_timeout=1)
    with TestClient(app, base_url="http://localhost") as client:
        task_id = client.post("/api/v1/tasks", json=payload).json()["task_id"]
        approval = wait_for_pending_approval(client, task_id)
        wait_for_status(client, task_id, "failed")
        url = f"/api/v1/tasks/{task_id}/approvals/{approval['approval_id']}"
        assert client.get(url).json()["state"] == "expired"
        assert client.post(url, json={"decision": "approve", "operation_digest": approval["operation_digest"]}).status_code == 409

        other_id = client.post("/api/v1/tasks", json=payload).json()["task_id"]
        other = wait_for_pending_approval(client, other_id)
        cancelled = client.post(f"/api/v1/tasks/{other_id}/cancel")
        assert cancelled.status_code == 200 and cancelled.json()["status"] == "cancellation_requested"
        wait_for_status(client, other_id, "cancelled")
        other_url = f"/api/v1/tasks/{other_id}/approvals/{other['approval_id']}"
        assert client.get(other_url).json()["state"] == "cancelled"
        assert client.post(other_url, json={"decision": "approve", "operation_digest": other["operation_digest"]}).status_code == 409


def test_shutdown_wakes_approval_wait_and_invalidates_ticket(workspace, payload):
    from uuid import UUID

    app = create_app(workspace, executor=SimulatedApprovalExecutor(), approval_timeout=1)
    with TestClient(app, base_url="http://localhost") as client:
        task_id = client.post("/api/v1/tasks", json=payload).json()["task_id"]
        approval = wait_for_pending_approval(client, task_id)
    registry = app.state.task_manager.registry
    assert registry.get(UUID(task_id)).status is TaskStatus.CANCELLED
    assert registry.get_approval(UUID(task_id), UUID(approval["approval_id"])).state.value == "cancelled"


def test_demo_factory_enables_only_simulated_approvals(workspace, payload, monkeypatch):
    monkeypatch.setenv("DEVAGENT_WORKSPACE_ROOT", str(workspace))
    app = create_approval_demo_app()
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/health").json()["execution_mode"] == "simulated"
        task_id = client.post("/api/v1/tasks", json=payload).json()["task_id"]
        wait_for_pending_approval(client, task_id)
        assert client.post(f"/api/v1/tasks/{task_id}/cancel").status_code == 200
        wait_for_status(client, task_id, "cancelled")


def test_runtime_factory_requires_explicit_enablement_and_valid_token(workspace):
    from devagent.service.api import create_runtime_app

    def provider_factory():
        pytest.fail("provider must not be initialized")

    with pytest.raises((ValueError, RuntimeError)):
        create_runtime_app(workspace, enabled=False, service_token="t" * 32,
                           provider_factory=provider_factory)
    for token in ("", "short", "x" * 31):
        with pytest.raises((ValueError, RuntimeError)):
            create_runtime_app(workspace, enabled=True, service_token=token,
                               provider_factory=provider_factory)


def test_runtime_bearer_and_explicit_model_data_consent(workspace, payload):
    from devagent.service.api import create_runtime_app

    token = "t" * 32
    calls = []

    def provider_factory():
        calls.append(True)
        pytest.fail("provider must stay lazy before a proposal")

    app = create_runtime_app(workspace, enabled=True, service_token=token,
                             provider_factory=provider_factory)
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/health").json()["execution_mode"] == "runtime"
        for headers in ({}, {"Authorization": "Bearer wrong"}):
            assert client.get("/api/v1/tasks", headers=headers).status_code == 401
            assert client.post("/api/v1/tasks", headers=headers, json=payload).status_code == 401
        assert client.get(f"/api/v1/tasks?token={token}").status_code == 401
        auth = {"Authorization": f"Bearer {token}"}
        assert client.post("/api/v1/tasks", headers=auth, json=payload).status_code in {400, 403, 422}
        assert client.post("/api/v1/tasks", headers=auth,
                           json={**payload, "allow_model_data": 1}).status_code == 422
        assert client.get("/api/v1/tasks", headers=auth).json() == []
        assert calls == []
        created = client.post("/api/v1/tasks", headers=auth,
                              json={**payload, "allow_model_data": True})
        assert created.status_code == 201
        task_id = created.json()["task_id"]
        for suffix in ("", "/approvals", "/events"):
            assert client.get(f"/api/v1/tasks/{task_id}{suffix}").status_code == 401
        assert client.post(f"/api/v1/tasks/{task_id}/cancel").status_code == 401
        assert client.get("/openapi.json").json()["components"]["securitySchemes"]
        assert client.post(f"/api/v1/tasks/{task_id}/cancel", headers=auth).status_code == 200
        assert calls == []


def wait_runtime_approvals(client, task_id, headers, timeout=5):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        response = client.get(f"/api/v1/tasks/{task_id}/approvals", headers=headers)
        assert response.status_code == 200
        pending = [item for item in response.json() if item["state"] == "pending"]
        if pending:
            return pending[0]
        sleep(0.01)
    pytest.fail("runtime approval did not become pending")


def wait_runtime_status(client, task_id, headers, expected, timeout=5):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        result = client.get(f"/api/v1/tasks/{task_id}", headers=headers).json()
        if result["status"] == expected:
            return result
        sleep(0.01)
    pytest.fail(f"runtime task did not reach {expected}")


def test_runtime_denied_baseline_starts_no_tool_or_model(workspace, payload):
    from devagent.service.api import create_runtime_app

    token = "r" * 32
    calls = []
    def provider_factory():
        calls.append(True)
        pytest.fail("provider must not be initialized after baseline refusal")
    original = (workspace / "calculator.py").read_bytes()
    app = create_runtime_app(workspace, enabled=True, service_token=token,
                             provider_factory=provider_factory)
    auth = {"Authorization": f"Bearer {token}"}
    with TestClient(app, base_url="http://localhost") as client:
        request = {**payload, "strategy": "single", "allow_model_data": True}
        task_id = client.post("/api/v1/tasks", json=request, headers=auth).json()["task_id"]
        approval = wait_runtime_approvals(client, task_id, auth)
        assert approval["operation"] == "run_tests"
        assert "Command: pytest" in approval["preview"]
        assert str(workspace) not in approval["preview"]
        decision = {"decision": "deny", "operation_digest": approval["operation_digest"]}
        url = f"/api/v1/tasks/{task_id}/approvals/{approval['approval_id']}"
        assert client.get(url).status_code == 401
        assert client.post(url, json=decision).status_code == 401
        wrong_digest = "a" * 64 if approval["operation_digest"] != "a" * 64 else "b" * 64
        assert client.post(url, json={"decision": "approve", "operation_digest": wrong_digest},
                           headers=auth).status_code == 409
        assert client.get(url, headers=auth).json()["state"] == "pending"
        assert client.post(url, json=decision, headers=auth).status_code == 200
        deadline = monotonic() + 5
        while monotonic() < deadline:
            result = client.get(f"/api/v1/tasks/{task_id}", headers=auth).json()
            if result["status"] in {"failed", "completed", "cancelled", "interrupted"}:
                break
            sleep(0.01)
        else:
            pytest.fail("runtime task did not terminate")
        assert result["status"] == "failed"
        assert result["runtime_summary"]["repair_status"] == "approval_denied"
        assert result["runtime_summary"]["approval_outcome"] == "denied"
        assert result["runtime_summary"]["write_attempted"] is False
        stream = client.get(f"/api/v1/tasks/{task_id}/events", headers=auth).text
        assert "tool_call_started" not in stream and "model_call_started" not in stream
        assert token not in stream and str(workspace) not in stream
    assert calls == []
    assert (workspace / "calculator.py").read_bytes() == original


def test_runtime_serializes_waiting_tasks(workspace, payload):
    from devagent.service.api import create_runtime_app

    nested = workspace / "nested"
    nested.mkdir()
    (nested / "calculator.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    app = create_runtime_app(workspace, enabled=True, service_token="s" * 32,
                             provider_factory=lambda: pytest.fail("unexpected provider call"))
    auth = {"Authorization": "Bearer " + "s" * 32}
    with TestClient(app, base_url="http://localhost") as client:
        request = {**payload, "allow_model_data": True}
        first = client.post("/api/v1/tasks", headers=auth, json=request).json()["task_id"]
        wait_runtime_approvals(client, first, auth)
        second = client.post("/api/v1/tasks", headers=auth,
                             json={**request, "workspace": "nested"}).json()["task_id"]
        assert client.get(f"/api/v1/tasks/{second}", headers=auth).json()["status"] == "pending"
        assert client.post(f"/api/v1/tasks/{first}/cancel", headers=auth).status_code == 200
        wait_runtime_status(client, first, auth, "cancelled")
        events = client.get(f"/api/v1/tasks/{first}/events", headers=auth).text
        assert "model_call_started" not in events and "tool_call_started" not in events
        wait_runtime_approvals(client, second, auth)
        assert client.post(f"/api/v1/tasks/{second}/cancel", headers=auth).status_code == 200


def test_runtime_approval_timeout_is_distinct_from_denial(workspace, payload, monkeypatch):
    from devagent.service.api import create_runtime_app

    tick = [100.0]
    monkeypatch.setattr("devagent.service.registry.monotonic", lambda: tick[0])
    monkeypatch.setattr("devagent.service.manager.monotonic", lambda: tick[0])
    app = create_runtime_app(workspace, enabled=True, service_token="e" * 32,
                             provider_factory=lambda: pytest.fail("provider must stay uninitialized"))
    auth = {"Authorization": "Bearer " + "e" * 32}
    with TestClient(app, base_url="http://localhost") as client:
        task_id = client.post("/api/v1/tasks", headers=auth,
            json={**payload, "strategy": "single", "allow_model_data": True}).json()["task_id"]
        approval = wait_runtime_approvals(client, task_id, auth)
        tick[0] = 1000.0
        deadline = monotonic() + 5
        while monotonic() < deadline:
            result = client.get(f"/api/v1/tasks/{task_id}", headers=auth).json()
            if result["status"] in {"failed", "completed", "cancelled", "interrupted"}:
                break
            sleep(0.01)
        else:
            pytest.fail("runtime task did not terminate after approval timeout")
        assert result["status"] == "failed"
        assert result["runtime_summary"]["repair_status"] == "approval_denied"
        assert result["runtime_summary"]["approval_outcome"] == "expired"
        detail = client.get(f"/api/v1/tasks/{task_id}/approvals/{approval['approval_id']}", headers=auth)
        assert detail.json()["state"] == "expired"


def test_runtime_provider_instances_are_lazy_and_per_task(workspace, payload, monkeypatch):
    from devagent.coding.repair import RepairResult, RepairStatus
    from devagent.service.api import create_runtime_app

    instances = []
    class FakeProvider:
        last_usage = None
        def complete(self, messages, *, tools=None, tool_choice=None):
            return {"role": "assistant", "content": "NO_PATCH"}
    def provider_factory():
        instance = FakeProvider()
        instances.append(instance)
        return instance
    class FakeLoop:
        def __init__(self, actions, proposer, reviewer, **kwargs):
            self.proposer = proposer
        def run(self, task):
            self.proposer.provider.complete([{"role": "user", "content": task}],
                                            tools=None, tool_choice=None)
            return RepairResult(RepairStatus.NO_PATCH, "", None, None, None, 1, 0, False)
    monkeypatch.setattr("devagent.coding.repair.RepairLoop", FakeLoop)
    app = create_runtime_app(workspace, enabled=True, service_token="i" * 32,
                             provider_factory=provider_factory)
    auth = {"Authorization": "Bearer " + "i" * 32}
    with TestClient(app, base_url="http://localhost") as client:
        assert instances == []
        request = {**payload, "strategy": "single", "allow_model_data": True}
        for expected_count in (1, 2):
            task_id = client.post("/api/v1/tasks", json=request, headers=auth).json()["task_id"]
            deadline = monotonic() + 5
            while monotonic() < deadline:
                result = client.get(f"/api/v1/tasks/{task_id}", headers=auth).json()
                if result["status"] in {"completed", "failed", "cancelled", "interrupted"}:
                    break
                sleep(0.01)
            else:
                pytest.fail("fake runtime task did not finish")
            assert result["status"] == "failed"
            assert result["runtime_summary"]["repair_status"] == "no_patch"
            assert result["runtime_summary"]["api_usage"]["actual_total_tokens"] is None
            assert len(instances) == expected_count
            events = client.get(f"/api/v1/tasks/{task_id}/events", headers=auth).text
            assert "model_call_started" in events and "model_call_completed" in events
            assert "tool_call_started" not in events
    assert instances[0] is not instances[1]


def test_provider_initialization_failure_does_not_fabricate_call_event(workspace, payload, monkeypatch):
    from devagent.service.api import create_runtime_app

    class FakeLoop:
        def __init__(self, actions, proposer, reviewer, **kwargs):
            self.proposer = proposer
        def run(self, task):
            self.proposer.provider.complete([{"role": "user", "content": task}],
                                            tools=None, tool_choice=None)
            pytest.fail("provider initialization should fail")
    monkeypatch.setattr("devagent.coding.repair.RepairLoop", FakeLoop)
    def provider_factory():
        raise RuntimeError("synthetic private provider error")
    app = create_runtime_app(workspace, enabled=True, service_token="f" * 32,
                             provider_factory=provider_factory)
    auth = {"Authorization": "Bearer " + "f" * 32}
    with TestClient(app, base_url="http://localhost") as client:
        task_id = client.post("/api/v1/tasks", headers=auth,
            json={**payload, "strategy": "single", "allow_model_data": True}).json()["task_id"]
        result = wait_runtime_status(client, task_id, auth, "interrupted")
        assert "synthetic private provider error" not in str(result)
        events = client.get(f"/api/v1/tasks/{task_id}/events", headers=auth).text
        assert "model_call_started" not in events and "model_call_failed" not in events


def test_runtime_rejects_reused_provider_instance(workspace, payload, monkeypatch):
    from devagent.coding.repair import RepairResult, RepairStatus
    from devagent.service.api import create_runtime_app

    class Provider:
        last_usage = None
        def complete(self, messages, *, tools=None, tool_choice=None):
            return {"role": "assistant", "content": "NO_PATCH"}
    class FakeLoop:
        def __init__(self, actions, proposer, reviewer, **kwargs):
            self.proposer = proposer
        def run(self, task):
            self.proposer.provider.complete([{"role": "user", "content": task}],
                                            tools=None, tool_choice=None)
            return RepairResult(RepairStatus.NO_PATCH, "", None, None, None, 1, 0, False)
    monkeypatch.setattr("devagent.coding.repair.RepairLoop", FakeLoop)
    shared = Provider()
    app = create_runtime_app(workspace, enabled=True, service_token="r" * 32,
                             provider_factory=lambda: shared)
    auth = {"Authorization": "Bearer " + "r" * 32}
    with TestClient(app, base_url="http://localhost") as client:
        request = {**payload, "strategy": "single", "allow_model_data": True}
        first = client.post("/api/v1/tasks", json=request, headers=auth).json()["task_id"]
        wait_runtime_status(client, first, auth, "failed")
        second = client.post("/api/v1/tasks", json=request, headers=auth).json()["task_id"]
        wait_runtime_status(client, second, auth, "interrupted")
        events = client.get(f"/api/v1/tasks/{second}/events", headers=auth).text
        assert "model_call_started" not in events


def test_runtime_rechecks_workspace_after_core_approval(workspace, payload, monkeypatch):
    from devagent.coding.approval import ApprovalGate
    from devagent.service.api import create_runtime_app

    source = workspace / "calculator.py"
    original_approve = ApprovalGate.approve
    def approve_then_change(self, *args, **kwargs):
        result = original_approve(self, *args, **kwargs)
        source.write_text("def add(a, b):\n    return a * b\n", encoding="utf-8")
        return result
    monkeypatch.setattr(ApprovalGate, "approve", approve_then_change)
    calls = []
    def provider_factory():
        calls.append(True)
        pytest.fail("provider must not run after workspace mutation")
    auth = {"Authorization": "Bearer " + "w" * 32}
    app = create_runtime_app(workspace, enabled=True, service_token="w" * 32,
                             provider_factory=provider_factory)
    with TestClient(app, base_url="http://localhost") as client:
        task_id = client.post("/api/v1/tasks", headers=auth,
            json={**payload, "strategy": "single", "allow_model_data": True}).json()["task_id"]
        approval = wait_runtime_approvals(client, task_id, auth)
        response = client.post(f"/api/v1/tasks/{task_id}/approvals/{approval['approval_id']}",
            headers=auth, json={"decision": "approve", "operation_digest": approval["operation_digest"]})
        assert response.status_code == 200
        deadline = monotonic() + 5
        while monotonic() < deadline:
            result = client.get(f"/api/v1/tasks/{task_id}", headers=auth).json()
            if result["status"] in {"failed", "completed", "cancelled", "interrupted"}:
                break
            sleep(0.01)
        else:
            pytest.fail("runtime task did not terminate")
        assert result["status"] in {"failed", "interrupted"}
        assert result["runtime_summary"] is None or not result["runtime_summary"]["repair_verified"]
        events = client.get(f"/api/v1/tasks/{task_id}/events", headers=auth).text
        assert "model_call_started" not in events
        assert "tool_call_failed" in events
    assert calls == []


def test_runtime_cancel_waits_for_started_operation_and_retains_result(workspace, payload, monkeypatch):
    from devagent.coding.approved_actions import ApprovedCodingActions
    from devagent.coding.test_execution import CaseOutcome, CaseResult, SuiteResult, SuiteStatus
    from devagent.service.api import create_runtime_app

    started = Event()
    release = Event()
    def fake_synthetic_test(self, plan):
        started.set()
        assert release.wait(5)
        return SuiteResult(SuiteStatus.FAILED, cases=(
            CaseResult("test_public.py::test_add", CaseOutcome.FAILED, "call", "", ""),
        ))
    monkeypatch.setattr(ApprovedCodingActions, "run_tests", fake_synthetic_test)
    app = create_runtime_app(workspace, enabled=True, service_token="c" * 32,
                             provider_factory=lambda: pytest.fail("model must not run"))
    auth = {"Authorization": "Bearer " + "c" * 32}
    with TestClient(app, base_url="http://localhost") as client:
        try:
            task_id = client.post("/api/v1/tasks", headers=auth,
                json={**payload, "strategy": "single", "allow_model_data": True}).json()["task_id"]
            approval = wait_runtime_approvals(client, task_id, auth)
            assert client.post(f"/api/v1/tasks/{task_id}/approvals/{approval['approval_id']}",
                headers=auth, json={"decision": "approve", "operation_digest": approval["operation_digest"]}).status_code == 200
            assert started.wait(5)
            cancelled = client.post(f"/api/v1/tasks/{task_id}/cancel", headers=auth)
            assert cancelled.json()["status"] == "cancellation_requested"
            assert client.get(f"/api/v1/tasks/{task_id}", headers=auth).json()["status"] == "cancellation_requested"
            release.set()
            result = wait_runtime_status(client, task_id, auth, "cancelled")
            assert result["runtime_summary"]["baseline"]["status"] == "failed"
            assert result["runtime_summary"]["baseline"]["total_cases"] == 1
            events = client.get(f"/api/v1/tasks/{task_id}/events", headers=auth).text
            assert "tool_call_started" in events and "tool_call_completed" in events
            assert "model_call_started" not in events
        finally:
            release.set()


def test_runtime_preserves_completed_model_usage_after_cancel(workspace, payload, monkeypatch):
    from types import SimpleNamespace
    from devagent.coding.repair import RepairResult, RepairStatus
    from devagent.service.api import create_runtime_app

    started = Event()
    release = Event()
    class Provider:
        last_usage = None
        def complete(self, messages, *, tools=None, tool_choice=None):
            started.set()
            assert release.wait(5)
            self.last_usage = SimpleNamespace(prompt_tokens=2, completion_tokens=1, total_tokens=3)
            return {"role": "assistant", "content": "NO_PATCH"}
    class FakeLoop:
        def __init__(self, actions, proposer, reviewer, **kwargs):
            self.proposer = proposer
        def run(self, task):
            self.proposer.provider.complete([{"role": "user", "content": task}],
                                            tools=None, tool_choice=None)
            return RepairResult(RepairStatus.NO_PATCH, "", None, None, None, 1, 0, False)
    monkeypatch.setattr("devagent.coding.repair.RepairLoop", FakeLoop)
    app = create_runtime_app(workspace, enabled=True, service_token="m" * 32, provider_factory=Provider)
    auth = {"Authorization": "Bearer " + "m" * 32}
    with TestClient(app, base_url="http://localhost") as client:
        try:
            task_id = client.post("/api/v1/tasks", headers=auth,
                json={**payload, "strategy": "single", "allow_model_data": True}).json()["task_id"]
            assert started.wait(5)
            assert client.post(f"/api/v1/tasks/{task_id}/cancel", headers=auth).json()["status"] == "cancellation_requested"
            release.set()
            result = wait_runtime_status(client, task_id, auth, "cancelled")
            assert result["runtime_summary"]["api_usage"]["actual_total_tokens"] == 3
            events = client.get(f"/api/v1/tasks/{task_id}/events", headers=auth).text
            assert "model_call_started" in events and "model_call_completed" in events
            assert "tool_call_started" not in events
        finally:
            release.set()


def test_runtime_unknown_started_operation_is_interrupted(workspace, payload, monkeypatch):
    from devagent.coding.approved_actions import ApprovedCodingActions
    from devagent.service.api import create_runtime_app

    def unknown_test_result(self, plan):
        raise RuntimeError("private synthetic failure")
    monkeypatch.setattr(ApprovedCodingActions, "run_tests", unknown_test_result)
    app = create_runtime_app(workspace, enabled=True, service_token="u" * 32,
                             provider_factory=lambda: pytest.fail("model must not run"))
    auth = {"Authorization": "Bearer " + "u" * 32}
    with TestClient(app, base_url="http://localhost") as client:
        task_id = client.post("/api/v1/tasks", headers=auth,
            json={**payload, "strategy": "single", "allow_model_data": True}).json()["task_id"]
        approval = wait_runtime_approvals(client, task_id, auth)
        assert client.post(f"/api/v1/tasks/{task_id}/approvals/{approval['approval_id']}",
            headers=auth, json={"decision": "approve", "operation_digest": approval["operation_digest"]}).status_code == 200
        result = wait_runtime_status(client, task_id, auth, "interrupted")
        assert "private synthetic failure" not in str(result)
        events = client.get(f"/api/v1/tasks/{task_id}/events", headers=auth).text
        assert "tool_call_started" in events and "tool_call_failed" in events
        assert "private synthetic failure" not in events


def test_runtime_multi_budget_limits_actual_model_calls(workspace, payload, monkeypatch):
    from devagent.coding.approved_actions import ApprovedCodingActions
    from devagent.coding.benchmark import BENCHMARK_TASKS
    from devagent.coding.test_execution import CaseOutcome, CaseResult, SuiteResult, SuiteStatus
    from devagent.orchestration.benchmark import ReferenceMultiRoleProvider
    from devagent.service.api import create_runtime_app

    def fake_failing_tests(self, plan):
        return SuiteResult(SuiteStatus.FAILED, cases=(
            CaseResult("test_public.py::test_add", CaseOutcome.FAILED, "call", "", ""),
        ))
    monkeypatch.setattr(ApprovedCodingActions, "run_tests", fake_failing_tests)
    task = BENCHMARK_TASKS[0]
    app = create_runtime_app(workspace, enabled=True, service_token="b" * 32,
                             provider_factory=lambda: ReferenceMultiRoleProvider(task))
    auth = {"Authorization": "Bearer " + "b" * 32}
    original = (workspace / "calculator.py").read_bytes()
    with TestClient(app, base_url="http://localhost") as client:
        task_id = client.post("/api/v1/tasks", headers=auth, json={
            **payload, "strategy": "multi", "allow_model_data": True,
            "max_attempts": 1, "max_model_calls": 1,
        }).json()["task_id"]
        approval = wait_runtime_approvals(client, task_id, auth)
        assert client.post(f"/api/v1/tasks/{task_id}/approvals/{approval['approval_id']}",
            headers=auth, json={"decision": "approve", "operation_digest": approval["operation_digest"]}).status_code == 200
        result = wait_runtime_status(client, task_id, auth, "failed")
        multi = result["runtime_summary"]["multi_agent"]
        assert multi["budget_denials"] >= 1
        assert multi["role_usage"]["budget"]["attempted_model_calls"] == 1
        assert multi["role_usage"]["budget"]["max_model_calls"] == 1
        events = client.get(f"/api/v1/tasks/{task_id}/events", headers=auth).text
        assert events.count("event: model_call_started\n") == 1
    assert (workspace / "calculator.py").read_bytes() == original


@pytest.mark.skipif(os.environ.get("DEVAGENT_DOCKER_INTEGRATION") != "1",
                    reason="requires explicitly enabled Docker integration")
def test_runtime_reference_provider_real_docker_repair(tmp_path):
    from devagent.coding.benchmark import BENCHMARK_TASKS
    from devagent.orchestration.benchmark import ReferenceMultiRoleProvider
    from devagent.service.api import create_runtime_app

    task = BENCHMARK_TASKS[0]
    source = tmp_path / "solution.py"
    source.write_text(task.buggy_source, encoding="utf-8")
    tests = tmp_path / "test_public.py"
    tests.write_text(task.public_tests, encoding="utf-8")
    before_tests = tests.read_bytes()
    calls = []
    def provider_factory():
        provider = ReferenceMultiRoleProvider(task)
        calls.append(provider)
        return provider
    token = "q" * 32
    auth = {"Authorization": f"Bearer {token}"}
    app = create_runtime_app(tmp_path, enabled=True, service_token=token,
                             provider_factory=provider_factory)
    with TestClient(app, base_url="http://localhost") as client:
        created = client.post("/api/v1/tasks", headers=auth, json={
            "task": task.description, "editable_files": ["solution.py"],
            "strategy": "multi", "max_attempts": 1, "max_model_calls": 4,
            "allow_model_data": True,
        })
        assert created.status_code == 201
        task_id = created.json()["task_id"]
        approved = set()
        operations = []
        deadline = monotonic() + 45
        while monotonic() < deadline:
            approvals = client.get(f"/api/v1/tasks/{task_id}/approvals", headers=auth).json()
            for approval in approvals:
                if approval["state"] != "pending" or approval["approval_id"] in approved:
                    continue
                operations.append(approval["operation"])
                assert str(tmp_path) not in approval["preview"] and token not in approval["preview"]
                assert approval["operation_digest"] in approval["preview"]
                if approval["operation"] == "apply_patch":
                    assert "solution.py" in approval["preview"] and "Unified diff:" in approval["preview"]
                    assert "Preview digest:" in approval["preview"]
                else:
                    assert "Command: pytest" in approval["preview"] and "Source digest:" in approval["preview"]
                response = client.post(
                    f"/api/v1/tasks/{task_id}/approvals/{approval['approval_id']}", headers=auth,
                    json={"decision": "approve", "operation_digest": approval["operation_digest"]},
                )
                assert response.status_code == 200
                approved.add(approval["approval_id"])
            summary = client.get(f"/api/v1/tasks/{task_id}", headers=auth).json()
            if summary["status"] in {"completed", "failed", "cancelled", "interrupted"}:
                break
            sleep(0.01)
        else:
            pytest.fail("Docker repair did not terminate")
        assert summary["status"] == "completed", summary
        runtime = summary["runtime_summary"]
        assert runtime["repair_status"] == "verified" and runtime["repair_verified"] is True
        assert runtime["applied_patches"] == 1 and runtime["write_attempted"] is True
        assert runtime["latest"]["success"] is True
        assert runtime["api_usage"]["actual_total_tokens"] is None
        assert runtime["multi_agent"]["role_usage"]["budget"]["attempted_model_calls"] <= 4
        assert operations == ["run_tests", "apply_patch", "run_tests"]
        assert len(calls) == 1
        assert source.read_text(encoding="utf-8") == task.reference_source
        assert tests.read_bytes() == before_tests
        approvals = client.get(f"/api/v1/tasks/{task_id}/approvals", headers=auth).json()
        assert [item["state"] for item in approvals] == ["consumed"] * 3
        events = client.get(f"/api/v1/tasks/{task_id}/events", headers=auth).text
        assert "tool_call_started" in events and "model_call_started" in events
        assert token not in events and task.reference_source not in events and str(tmp_path) not in events
