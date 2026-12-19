from uuid import uuid4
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
