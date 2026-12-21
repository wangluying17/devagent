
from pathlib import Path
import asyncio

import pytest

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from devagent.service.deployment import (
    MAX_REQUEST_BYTES,
    attach_dashboard,
    create_demo_web_app,
    create_runtime_web_app,
    _workspace_directory,
    _web_directory,
    DeploymentGuard,
)


@pytest.fixture
def dist(tmp_path):
    directory = tmp_path / "dist"
    assets = directory / "assets"

    assets.mkdir(parents=True)

    (directory / "index.html").write_text(
        "<html><body>DevAgent Dashboard</body></html>",
        encoding="utf-8",
    )

    (assets / "app.js").write_text(
        "console.log('devagent');",
        encoding="utf-8",
    )

    return directory


@pytest.fixture
def workspace(tmp_path):
    directory = tmp_path / "workspace"
    directory.mkdir()

    (directory / "calculator.py").write_text(
        "def add(a, b):\n    return a - b\n",
        encoding="utf-8",
    )

    return directory


@pytest.fixture
def client(dist):
    app = FastAPI()

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/api/v1/echo")
    async def echo(request: Request):
        body = await request.body()
        return {"size": len(body)}

    attach_dashboard(app, dist)

    with TestClient(
        app,
        base_url="http://127.0.0.1:8000",
    ) as test_client:
        yield test_client


def test_dashboard_index(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "DevAgent Dashboard" in response.text


def test_dashboard_asset(client):
    response = client.get("/assets/app.js")

    assert response.status_code == 200
    assert "devagent" in response.text


def test_dashboard_head(client):
    response = client.head("/")

    assert response.status_code == 200
    assert response.content == b""


def test_health_route_preserved(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_unknown_api_not_replaced_by_dashboard(client):
    response = client.get("/api/v1/unknown")

    assert response.status_code == 404
    assert "DevAgent Dashboard" not in response.text


def test_missing_asset(client):
    response = client.get("/assets/missing.js")

    assert response.status_code == 404


def test_security_headers(client):
    response = client.get("/")

    assert response.headers[
        "X-Content-Type-Options"
    ] == "nosniff"

    assert response.headers[
        "X-Frame-Options"
    ] == "DENY"

    assert response.headers[
        "Referrer-Policy"
    ] == "no-referrer"

    assert response.headers[
        "Cache-Control"
    ] == "no-store"

    assert "frame-ancestors 'none'" in response.headers[
        "Content-Security-Policy"
    ]


def test_untrusted_host_rejected(client):
    response = client.get(
        "/",
        headers={"Host": "example.invalid"},
    )

    assert response.status_code == 400


@pytest.mark.parametrize(
    "origin",
    [
        "https://example.invalid",
        "null",
        "http://127.0.0.1:9999",
    ],
)
def test_untrusted_origin_rejected(client, origin):
    response = client.post(
        "/api/v1/echo",
        content=b"hello",
        headers={"Origin": origin},
    )

    assert response.status_code == 403


@pytest.mark.parametrize(
    "origin",
    [
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ],
)
def test_local_origin_allowed(client, origin):
    response = client.post(
        "/api/v1/echo",
        content=b"hello",
        headers={"Origin": origin},
    )

    assert response.status_code == 200
    assert response.json() == {"size": 5}


def test_cli_request_without_origin_allowed(client):
    response = client.post(
        "/api/v1/echo",
        content=b"hello",
    )

    assert response.status_code == 200


def test_exact_body_limit(client):
    response = client.post(
        "/api/v1/echo",
        content=b"x" * MAX_REQUEST_BYTES,
    )

    assert response.status_code == 200
    assert response.json() == {
        "size": MAX_REQUEST_BYTES,
    }


def test_oversized_body_rejected(client):
    response = client.post(
        "/api/v1/echo",
        content=b"x" * (MAX_REQUEST_BYTES + 1),
    )

    assert response.status_code == 413


def test_chunked_oversized_body_rejected(client):
    def chunks():
        yield b"x" * MAX_REQUEST_BYTES
        yield b"x"

    response = client.post(
        "/api/v1/echo",
        content=chunks(),
    )

    assert response.status_code == 413


def test_invalid_dashboard_rejected(tmp_path):
    app = FastAPI()

    with pytest.raises(RuntimeError):
        attach_dashboard(app, tmp_path)


def test_external_asset_symlink_rejected(
    dist,
    tmp_path,
    client,
):
    private = tmp_path / "private.txt"

    private.write_text(
        "synthetic-private-data",
        encoding="utf-8",
    )

    (dist / "assets" / "leak.txt").symlink_to(private)

    response = client.get("/assets/leak.txt")

    assert response.status_code == 404
    assert "synthetic-private-data" not in response.text


def test_workspace_overlaps_dashboard(
    dist,
    monkeypatch,
):
    monkeypatch.setenv(
        "DEVAGENT_WORKSPACE_ROOT",
        str(dist.parent),
    )

    with pytest.raises(
        RuntimeError,
        match="overlaps",
    ):
        _workspace_directory(dist)


def test_runtime_requires_explicit_enable(monkeypatch):
    monkeypatch.delenv(
        "DEVAGENT_SERVICE_ENABLE_RUNTIME",
        raising=False,
    )

    with pytest.raises(
        RuntimeError,
        match="not enabled",
    ):
        create_runtime_web_app()


def test_runtime_requires_token(monkeypatch):
    monkeypatch.setenv(
        "DEVAGENT_SERVICE_ENABLE_RUNTIME",
        "1",
    )

    monkeypatch.delenv(
        "DEVAGENT_SERVICE_TOKEN",
        raising=False,
    )

    with pytest.raises(
        RuntimeError,
        match="token",
    ):
        create_runtime_web_app()


def test_demo_factory(
    dist,
    workspace,
    monkeypatch,
):
    monkeypatch.setenv(
        "DEVAGENT_WEB_DIST",
        str(dist),
    )

    monkeypatch.setenv(
        "DEVAGENT_WORKSPACE_ROOT",
        str(workspace),
    )

    monkeypatch.delenv(
        "DEVAGENT_SERVICE_ENABLE_RUNTIME",
        raising=False,
    )

    monkeypatch.delenv(
        "DEVAGENT_SERVICE_TOKEN",
        raising=False,
    )

    app = create_demo_web_app()

    with TestClient(
        app,
        base_url="http://127.0.0.1:8000",
    ) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").status_code == 200

        assert client.get(
            "/api/v1/tasks"
        ).status_code == 200


@pytest.mark.parametrize("host", ["localhost", "localhost:5173", "127.0.0.1:9999", "localhost:8000.evil"])
def test_deployment_rejects_wrong_host_port(client, host):
    assert client.get("/health", headers={"Host": host}).status_code == 400


def test_dashboard_root_symlink_rejected(dist, tmp_path, monkeypatch):
    link = tmp_path / "linked-dist"
    link.symlink_to(dist, target_is_directory=True)
    monkeypatch.setenv("DEVAGENT_WEB_DIST", str(link))
    with pytest.raises(RuntimeError):
        _web_directory()


def test_symlink_to_internal_asset_is_also_rejected(dist, client):
    (dist / "assets" / "alias.js").symlink_to(dist / "assets" / "app.js")
    assert client.get("/assets/alias.js").status_code == 404


def test_encoded_asset_traversal_is_rejected(client):
    assert client.get("/assets/%2e%2e/index.html").status_code == 404


def test_workspace_symlink_overlap_rejected(dist, tmp_path, monkeypatch):
    link = tmp_path / "workspace-link"
    link.symlink_to(dist, target_is_directory=True)
    monkeypatch.setenv("DEVAGENT_WORKSPACE_ROOT", str(link))
    with pytest.raises(RuntimeError, match="overlaps"):
        _workspace_directory(dist)


def test_dashboard_rejects_symlink_root_and_redacts_server_errors(dist, tmp_path):
    link = tmp_path / "linked-dashboard"
    link.symlink_to(dist, target_is_directory=True)
    with pytest.raises(RuntimeError):
        attach_dashboard(FastAPI(), link)

    app = FastAPI(debug=True)
    @app.get("/api/v1/fail")
    def fail():
        raise RuntimeError("synthetic-private-secret /private/example")
    attach_dashboard(app, dist)
    with TestClient(app, base_url="http://localhost:8000", raise_server_exceptions=False) as client:
        response = client.get("/api/v1/fail")
        assert response.status_code == 500
        assert "synthetic-private-secret" not in response.text
        assert "/private/example" not in response.text
        assert "Traceback" not in response.text


def _asgi_request(messages, headers=(), method="POST"):
    async def scenario():
        sent = []
        called = []
        iterator = iter(messages)

        async def receive():
            return next(iterator)

        async def send(message):
            sent.append(message)

        async def app(scope, recv, output):
            called.append(await recv())
            await output({"type": "http.response.start", "status": 200, "headers": []})
            await output({"type": "http.response.body", "body": b"ok"})

        scope = {"type": "http", "method": method, "path": "/api/v1/test",
                 "headers": [(b"host", b"localhost:8000"), *headers]}
        await DeploymentGuard(app)(scope, receive, send)
        return sent, called
    return asyncio.run(asyncio.wait_for(scenario(), 2))


def test_asgi_chunked_body_limit_and_replay():
    messages = [{"type": "http.request", "body": b"x" * (MAX_REQUEST_BYTES // 2), "more_body": True},
                {"type": "http.request", "body": b"x" * (MAX_REQUEST_BYTES // 2), "more_body": False}]
    sent, called = _asgi_request(messages, [(b"transfer-encoding", b"chunked")])
    assert sent[0]["status"] == 200 and len(called[0]["body"]) == MAX_REQUEST_BYTES
    messages[1]["body"] += b"x"
    sent, called = _asgi_request(messages, [(b"transfer-encoding", b"chunked")])
    assert sent[0]["status"] == 413 and not called


@pytest.mark.parametrize("headers", [
    [(b"content-length", b"1"), (b"content-length", b"1")],
    [(b"content-length", b"-1")],
    [(b"content-length", b"1"), (b"transfer-encoding", b"chunked")],
    [(b"transfer-encoding", b"chunked"), (b"transfer-encoding", b"chunked")],
    [(b"origin", b"http://localhost:8000"), (b"origin", b"http://localhost:8000")],
    [(b"host", b"localhost:8000")],
])
def test_asgi_duplicate_or_invalid_headers_rejected(headers):
    sent, called = _asgi_request([{"type": "http.request", "body": b"x"}], headers)
    assert sent[0]["status"] in {400, 403} and not called


def test_asgi_disconnect_does_not_call_downstream():
    sent, called = _asgi_request([{"type": "http.disconnect"}])
    assert sent == [] and called == []


def test_asgi_timeout_does_not_call_downstream(monkeypatch):
    monkeypatch.setattr("devagent.service.deployment.BODY_TIMEOUT_SECONDS", 0.01)
    async def scenario():
        sent = []
        async def receive():
            await asyncio.sleep(1)
        async def send(message):
            sent.append(message)
        async def app(*args):
            pytest.fail("timed out request reached the app")
        scope = {"type": "http", "method": "POST", "path": "/api/v1/test",
                 "headers": [(b"host", b"localhost:8000")]}
        await DeploymentGuard(app)(scope, receive, send)
        assert sent[0]["status"] == 408
    asyncio.run(asyncio.wait_for(scenario(), 1))


def test_asgi_sse_response_is_not_buffered():
    async def scenario():
        sent = []
        first_sent = asyncio.Event()
        release = asyncio.Event()
        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}
        async def send(message):
            sent.append(message)
            if message.get("body") == b"first":
                first_sent.set()
        async def app(scope, recv, output):
            await output({"type": "http.response.start", "status": 200, "headers": []})
            await output({"type": "http.response.body", "body": b"first", "more_body": True})
            await release.wait()
            await output({"type": "http.response.body", "body": b"second", "more_body": False})
        scope = {"type": "http", "method": "GET", "path": "/api/v1/tasks/1/events",
                 "headers": [(b"host", b"localhost:8000")]}
        task = asyncio.create_task(DeploymentGuard(app)(scope, receive, send))
        try:
            await asyncio.wait_for(first_sent.wait(), 1)
            assert not task.done()
            assert sent[-1]["body"] == b"first"
        finally:
            release.set()
            await task
    asyncio.run(asyncio.wait_for(scenario(), 2))


def test_asgi_exception_after_start_does_not_send_second_status():
    async def scenario():
        sent = []
        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}
        async def send(message):
            sent.append(message)
        async def app(scope, recv, output):
            await output({"type": "http.response.start", "status": 200, "headers": []})
            raise RuntimeError("synthetic private exception")
        scope = {"type": "http", "method": "GET", "path": "/api/v1/tasks/1/events",
                 "headers": [(b"host", b"localhost:8000")]}
        with pytest.raises(RuntimeError):
            await DeploymentGuard(app)(scope, receive, send)
        assert [m["status"] for m in sent if m["type"] == "http.response.start"] == [200]
    asyncio.run(asyncio.wait_for(scenario(), 2))


def test_runtime_dashboard_preserves_auth_consent_and_sse(dist, workspace, monkeypatch):
    from uuid import uuid4
    from time import monotonic, sleep
    from devagent.service.api import create_runtime_app

    token = "synthetic-" + "a" * 40
    calls = []
    def provider():
        calls.append(True)
        pytest.fail("provider must remain uninitialized")

    monkeypatch.setenv("DEVAGENT_WEB_DIST", str(dist))
    monkeypatch.setenv("DEVAGENT_WORKSPACE_ROOT", str(workspace))
    monkeypatch.setenv("DEVAGENT_SERVICE_ENABLE_RUNTIME", "1")
    monkeypatch.setenv("DEVAGENT_SERVICE_TOKEN", token)
    monkeypatch.setattr("devagent.service.deployment.create_runtime_app", lambda: create_runtime_app(
        workspace, enabled=True, service_token=token, provider_factory=provider,
    ))
    app = create_runtime_web_app()
    auth = {"Authorization": f"Bearer {token}"}
    payload = {"task": "synthetic task", "workspace": ".", "editable_files": ["calculator.py"]}
    with TestClient(app, base_url="http://localhost:8000") as client:
        assert client.get("/health").json()["execution_mode"] == "runtime"
        assert client.get("/api/v1/tasks").status_code == 401
        assert client.get("/api/v1/tasks", headers={"Authorization": "Bearer incorrect"}).status_code == 401
        assert client.get(f"/api/v1/tasks?token={token}").status_code == 401
        assert client.get("/api/v1/tasks", headers=auth).status_code == 200
        assert client.post("/api/v1/tasks", headers=auth, json=payload).status_code == 403
        assert not calls
        task = client.post("/api/v1/tasks", headers=auth, json={**payload, "allow_model_data": True})
        assert task.status_code == 201
        task_id = task.json()["task_id"]
        assert client.get(f"/api/v1/tasks/{task_id}/events").status_code == 401
        assert client.get(f"/api/v1/tasks/{task_id}/approvals").status_code == 401
        deadline = monotonic() + 5
        while monotonic() < deadline:
            approvals = client.get(f"/api/v1/tasks/{task_id}/approvals", headers=auth).json()
            if approvals:
                break
            sleep(0.01)
        else:
            pytest.fail("approval was not created")
        approval = approvals[0]
        wrong = f"/api/v1/tasks/{uuid4()}/approvals/{approval['approval_id']}"
        assert client.get(wrong, headers=auth).status_code == 404
        assert client.post(wrong, headers=auth, json={"decision": "approve",
                           "operation_digest": approval["operation_digest"]}).status_code == 404
        other = client.post("/api/v1/tasks", headers=auth,
                            json={**payload, "allow_model_data": True})
        assert other.status_code == 201
        other_id = other.json()["task_id"]
        wrong_task = f"/api/v1/tasks/{other_id}/approvals/{approval['approval_id']}"
        assert client.get(wrong_task, headers=auth).status_code == 404
        assert client.post(wrong_task, headers=auth, json={"decision": "approve",
                           "operation_digest": approval["operation_digest"]}).status_code == 404
        assert client.post(f"/api/v1/tasks/{other_id}/cancel", headers=auth).status_code == 200
        assert client.post(f"/api/v1/tasks/{task_id}/cancel", headers=auth).status_code == 200
        while monotonic() < deadline:
            summary = client.get(f"/api/v1/tasks/{task_id}", headers=auth).json()
            if summary["status"] == "cancelled":
                break
            sleep(0.01)
        else:
            pytest.fail("task was not cancelled")
        response = client.get(f"/api/v1/tasks/{task_id}/events", headers=auth)
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["x-accel-buffering"] == "no"
        assert "task_cancellation_requested" in response.text
        assert token not in response.text and str(workspace) not in response.text
    assert not calls
