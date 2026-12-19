from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from devagent.service.api import create_app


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