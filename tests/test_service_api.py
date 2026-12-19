from uuid import uuid4
from threading import Event
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from devagent.service.api import create_app
from devagent.service.executor import ExecutionOutcome, SimulatedTaskExecutor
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
