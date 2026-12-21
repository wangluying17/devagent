
"""Local dashboard deployment and HTTP security boundaries."""

import argparse
import asyncio
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from starlette.datastructures import MutableHeaders
from starlette.middleware.trustedhost import TrustedHostMiddleware

from devagent.service.api import (
    create_approval_demo_app,
    create_runtime_app,
)


MAX_REQUEST_BYTES = 64 * 1024
BODY_TIMEOUT_SECONDS = 10

ALLOWED_ORIGINS = frozenset({
    b"http://127.0.0.1:8000",
    b"http://localhost:8000",
})

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "font-src 'self' data:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'; "
    "form-action 'self'"
)


class DeploymentGuard:
    """Enforce bounded requests and same-origin access."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        headers = scope.get("headers", [])

        async def secure_send(message):
            if message["type"] == "http.response.start":
                response_headers = MutableHeaders(
                    scope=message
                )

                response_headers["X-Content-Type-Options"] = (
                    "nosniff"
                )

                response_headers["X-Frame-Options"] = "DENY"
                response_headers["Referrer-Policy"] = (
                    "no-referrer"
                )

                response_headers["Permissions-Policy"] = (
                    "camera=(), microphone=(), geolocation=()"
                )

                response_headers["Cache-Control"] = "no-store"

                if path == "/" or path.startswith("/assets/"):
                    response_headers[
                        "Content-Security-Policy"
                    ] = CONTENT_SECURITY_POLICY

            await send(message)

        async def reject(status_code, detail):
            response = JSONResponse(
                status_code=status_code,
                content={"detail": detail},
            )
            await response(scope, receive, secure_send)

        hosts = [value for key, value in headers if key.lower() == b"host"]
        if len(hosts) != 1 or hosts[0].lower() not in {b"127.0.0.1:8000", b"localhost:8000"}:
            await reject(400, "untrusted host")
            return

        origins = [value for key, value in headers if key.lower() == b"origin"]
        if origins and (len(origins) != 1 or origins[0] not in ALLOWED_ORIGINS):
            await reject(403, "untrusted origin")
            return

        # bound request bodies without buffering the response stream
        lengths = [
            value
            for key, value in headers
            if key.lower() == b"content-length"
        ]
        transfer_encodings = [value for key, value in headers if key.lower() == b"transfer-encoding"]
        if (len(transfer_encodings) > 1 or (lengths and transfer_encodings)
                or (transfer_encodings and transfer_encodings[0].strip().lower() != b"chunked")):
            await reject(400, "invalid transfer encoding")
            return

        if lengths:
            if (
                len(lengths) != 1
                or len(lengths[0]) > 20
                or not lengths[0].isdigit()
            ):
                await reject(
                    400,
                    "invalid content length",
                )
                return

            if int(lengths[0]) > MAX_REQUEST_BYTES:
                await reject(
                    413,
                    "request body too large",
                )
                return

        body = bytearray()

        try:
            async with asyncio.timeout(
                BODY_TIMEOUT_SECONDS
            ):
                while True:
                    message = await receive()

                    if message["type"] == "http.disconnect":
                        return

                    if message["type"] != "http.request":
                        await reject(400, "invalid request")
                        return

                    chunk = message.get("body", b"")

                    if (
                        len(body) + len(chunk)
                        > MAX_REQUEST_BYTES
                    ):
                        await reject(
                            413,
                            "request body too large",
                        )
                        return

                    body.extend(chunk)

                    if not message.get("more_body", False):
                        break

        except TimeoutError:
            await reject(408, "request body timeout")
            return

        if lengths and int(lengths[0]) != len(body):
            await reject(400, "content length mismatch")
            return

        delivered = False

        async def replay_receive():
            nonlocal delivered

            if not delivered:
                delivered = True

                return {
                    "type": "http.request",
                    "body": bytes(body),
                    "more_body": False,
                }

            return await receive()

        await self.app(
            scope,
            replay_receive,
            secure_send,
        )
        return



def _web_directory() -> Path:
    requested = Path(
        os.environ.get(
            "DEVAGENT_WEB_DIST",
            "web/dist",
        )
    ).expanduser()

    if requested.is_symlink():
        raise RuntimeError("invalid dashboard build")
    directory = requested.resolve()

    if not directory.is_dir():
        raise RuntimeError(
            "dashboard build not found; run npm run build"
        )

    index = directory / "index.html"
    assets = directory / "assets"

    if not index.is_file() or index.is_symlink():
        raise RuntimeError("invalid dashboard index")

    if not assets.is_dir() or assets.is_symlink():
        raise RuntimeError("invalid dashboard assets")

    return directory


def _workspace_directory(dist: Path) -> Path:
    dist = Path(dist).resolve(strict=True)
    value = os.environ.get("DEVAGENT_WORKSPACE_ROOT")

    if not value:
        raise RuntimeError(
            "DEVAGENT_WORKSPACE_ROOT is required"
        )

    workspace = Path(value).expanduser().resolve()

    if not workspace.is_dir():
        raise RuntimeError("workspace root does not exist")

    package = Path(__file__).resolve().parents[1]

    # keep editable workspaces separate from the running service
    for protected in (dist, package):
        if (
            workspace.is_relative_to(protected)
            or protected.is_relative_to(workspace)
        ):
            raise RuntimeError(
                "workspace overlaps protected service files"
            )

    return workspace


class _DashboardStaticFiles(StaticFiles):
    """Reject symlinked asset components as well as path escapes."""

    def lookup_path(self, path):
        if Path(path).is_absolute():
            return "", None
        candidate = Path(self.directory)
        for part in Path(path).parts:
            if part == "..":
                return "", None
            candidate = candidate / part
            if candidate.is_symlink():
                return "", None
        return super().lookup_path(path)


def attach_dashboard(
    app: FastAPI,
    dist: Path,
) -> FastAPI:
    """Attach built assets without replacing API routes."""

    dist = Path(dist)
    if dist.is_symlink() or not dist.is_dir():
        raise RuntimeError("invalid dashboard build")
    app.debug = False
    index = dist / "index.html"
    assets = dist / "assets"

    if (
        not index.is_file()
        or index.is_symlink()
        or not assets.is_dir()
        or assets.is_symlink()
    ):
        raise RuntimeError("invalid dashboard build")

    @app.api_route(
        "/",
        methods=["GET", "HEAD"],
        include_in_schema=False,
    )
    async def dashboard():
        return FileResponse(
            index,
            media_type="text/html",
        )

    app.mount(
        "/assets",
        _DashboardStaticFiles(
            directory=assets,
            follow_symlink=False,
        ),
        name="dashboard-assets",
    )

    app.add_middleware(DeploymentGuard)

    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["127.0.0.1", "localhost"],
    )

    return app


def create_demo_web_app() -> FastAPI:
    """Create the simulated dashboard deployment."""

    dist = _web_directory()

    _workspace_directory(dist)

    app = create_approval_demo_app()

    return attach_dashboard(app, dist)


def create_runtime_web_app() -> FastAPI:
    """Create an explicitly enabled local runtime deployment."""

    if os.environ.get(
        "DEVAGENT_SERVICE_ENABLE_RUNTIME"
    ) != "1":
        raise RuntimeError(
            "runtime execution is not enabled"
        )

    if not os.environ.get("DEVAGENT_SERVICE_TOKEN"):
        raise RuntimeError(
            "runtime service token is required"
        )

    dist = _web_directory()

    _workspace_directory(dist)

    app = create_runtime_app()

    return attach_dashboard(app, dist)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the local DevAgent dashboard",
    )

    parser.add_argument(
        "--mode",
        choices=["demo", "runtime"],
        default="demo",
    )

    args = parser.parse_args(argv)

    if args.mode == "runtime":
        app = create_runtime_web_app()
    else:
        app = create_demo_web_app()

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        workers=1,
        proxy_headers=False,
        access_log=False,
        limit_concurrency=64,
        timeout_keep_alive=5,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
