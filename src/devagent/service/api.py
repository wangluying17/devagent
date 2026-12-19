"""FastAPI application factory for the DevAgent service."""

from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import (
    TrustedHostMiddleware,
)
from starlette.datastructures import Headers

from .config import ServiceConfig, WorkspaceError
from .approvals import ApprovalConflict, ApprovalDecision, ApprovalState, ApprovalView
from .executor import SimulatedApprovalExecutor, TaskExecutor
from .events import EventStream, EventStreamingResponse
from .manager import (
    TaskConflictError,
    TaskManager,
    TaskManagerClosedError,
    TaskNotFoundError,
    TaskQueueFullError,
)
from .models import (
    HealthResponse,
    TaskCreate,
    TaskSummary,
)
from .registry import (
    ApprovalNotFoundError,
    RegistryFullError,
    TaskRegistry,
)


def _same_origin(scope, origin: str, host: str) -> bool:
    """Require an exact local origin, including scheme and effective port."""
    if (any(ord(char) <= 32 or ord(char) == 127 for char in origin + host)
            or any(char in origin for char in "?#\\")):
        return False
    try:
        source = urlsplit(origin)
        target = urlsplit(f"{scope['scheme']}://{host}")
        if (source.scheme not in {"http", "https"} or source.scheme != target.scheme
                or not source.hostname or source.username is not None or source.password is not None
                or source.path or source.query or source.fragment
                or not target.hostname or target.username is not None or target.password is not None
                or target.path or target.query or target.fragment):
            return False
        default_port = 443 if source.scheme == "https" else 80
        source_port = source.port if source.port is not None else default_port
        target_port = target.port if target.port is not None else default_port
        return source.hostname == target.hostname and source_port == target_port
    except ValueError:
        return False


class LocalRequestGuard:
    """Reject cross-origin writes and non-JSON approval decisions."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] in {"POST", "PUT", "PATCH", "DELETE"}:
            headers = Headers(scope=scope)
            origins = headers.getlist("origin")
            hosts = headers.getlist("host")
            if origins and (len(origins) != 1 or len(hosts) != 1
                            or not _same_origin(scope, origins[0], hosts[0])):
                await JSONResponse(status_code=403, content={"detail": "origin not allowed"})(scope, receive, send)
                return
            parts = scope["path"].strip("/").split("/")
            if (scope["method"] == "POST" and len(parts) == 6
                    and parts[:3] == ["api", "v1", "tasks"] and parts[4] == "approvals"):
                content_types = headers.getlist("content-type")
                if (len(content_types) != 1
                        or content_types[0].split(";", 1)[0].strip().lower() != "application/json"):
                    await JSONResponse(status_code=415, content={"detail": "JSON required"})(scope, receive, send)
                    return
        await self.app(scope, receive, send)


def create_app(
    workspace_root: str | Path | None = None,
    *,
    max_tasks: int = 128,
    executor: TaskExecutor | None = None,
    max_concurrency: int = 2,
    queue_capacity: int = 32,
    event_history_capacity: int = 128,
    max_event_connections: int = 16,
    heartbeat_interval: float = 10.0,
    approval_timeout: int = 120,
    approval_history_capacity: int = 16,
) -> FastAPI:

    if workspace_root is None:

        config = ServiceConfig.from_env(
            max_tasks=max_tasks,
            max_concurrency=max_concurrency,
            queue_capacity=queue_capacity,
            event_history_capacity=event_history_capacity,
            max_event_connections=max_event_connections,
            heartbeat_interval=heartbeat_interval,
            approval_timeout=approval_timeout,
            approval_history_capacity=approval_history_capacity,
        )

    else:

        config = ServiceConfig(
            workspace_root=Path(workspace_root),
            max_tasks=max_tasks,
            max_concurrency=max_concurrency,
            queue_capacity=queue_capacity,
            event_history_capacity=event_history_capacity,
            max_event_connections=max_event_connections,
            heartbeat_interval=heartbeat_interval,
            approval_timeout=approval_timeout,
            approval_history_capacity=approval_history_capacity,
        )

    registry = TaskRegistry(
        max_tasks=config.max_tasks,
        event_history_capacity=config.event_history_capacity,
        approval_history_capacity=config.approval_history_capacity,
    )

    event_stream = EventStream(
        registry,
        max_connections=config.max_event_connections,
        heartbeat_interval=config.heartbeat_interval,
    )

    manager = TaskManager(
        registry,
        executor,
        max_concurrency=config.max_concurrency,
        queue_capacity=config.queue_capacity,
        approval_timeout=config.approval_timeout,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await manager.start()
        try:
            yield
        finally:
            await manager.shutdown()

    app = FastAPI(
        title="DevAgent API",
        version="1.0.0",
        description=(
            "Local agent task management API. "
            "Execution is simulated when an executor is configured."
        ),
        lifespan=lifespan,
    )

    app.state.task_manager = manager
    app.state.event_stream = event_stream

    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=[
            "localhost",
            "127.0.0.1",
        ],
    )
    app.add_middleware(LocalRequestGuard)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request, exc):

        return JSONResponse(
            status_code=422,
            content={
                "detail": "invalid request"
            },
        )

    @app.get(
        "/health",
        response_model=HealthResponse,
    )
    def health():

        return HealthResponse(
            execution_enabled=executor is not None,
            execution_mode="simulated" if executor is not None else "disabled",
        )

    @app.post(
        "/api/v1/tasks",
        response_model=TaskSummary,
        status_code=201,
    )
    async def create_task(request: TaskCreate):

        try:

            workspace = config.resolve_workspace(
                request.workspace
            )

            editable_files = (
                config.resolve_editable_files(
                    workspace,
                    request.editable_files,
                )
            )

            return await manager.submit(
                request=request,
                workspace=workspace,
                editable_files=editable_files,
            )

        except WorkspaceError:

            raise HTTPException(
                status_code=422,
                detail="invalid workspace or editable files",
            ) from None

        except RegistryFullError:

            raise HTTPException(
                status_code=503,
                detail="task registry is full",
            ) from None

        except (TaskQueueFullError, TaskManagerClosedError):

            raise HTTPException(
                status_code=503,
                detail="task execution queue unavailable",
            ) from None

    @app.get(
        "/api/v1/tasks",
        response_model=list[TaskSummary],
    )
    def list_tasks():

        return registry.list_tasks()

    @app.get(
        "/api/v1/tasks/{task_id}",
        response_model=TaskSummary,
    )
    def get_task(task_id: UUID):

        task = registry.get(task_id)

        if task is None:
            raise HTTPException(
                status_code=404,
                detail="task not found",
            )

        return task

    @app.get("/api/v1/tasks/{task_id}/events")
    async def task_events(task_id: UUID, request: Request):
        snapshot = registry.events_after(task_id, 0)
        if snapshot is None:
            raise HTTPException(status_code=404, detail="task not found")
        raw_cursor = request.headers.get("last-event-id")
        if raw_cursor is None:
            cursor = 0
        elif (len(raw_cursor) > 19 or not raw_cursor
              or not raw_cursor.isascii() or not raw_cursor.isdecimal()):
            raise HTTPException(status_code=400, detail="invalid event cursor")
        else:
            cursor = int(raw_cursor)
        if cursor > snapshot.latest_sequence:
            raise HTTPException(status_code=400, detail="event cursor is in the future")
        if cursor < snapshot.earliest_sequence - 1:
            raise HTTPException(status_code=409, detail="event history is no longer available")
        lease = event_stream.acquire()
        if lease is None:
            raise HTTPException(status_code=503, detail="event stream capacity reached")
        try:
            return EventStreamingResponse(event_stream.stream(task_id, cursor, lease), lease)
        except BaseException:
            lease.release()
            raise

    @app.post(
        "/api/v1/tasks/{task_id}/cancel",
        response_model=TaskSummary,
    )
    async def cancel_task(task_id: UUID):
        try:
            return await manager.cancel(task_id)
        except TaskNotFoundError:
            raise HTTPException(status_code=404, detail="task not found") from None
        except TaskConflictError:
            raise HTTPException(status_code=409, detail="task is already finished") from None

    @app.get("/api/v1/tasks/{task_id}/approvals", response_model=list[ApprovalView])
    def list_approvals(task_id: UUID):
        approvals = registry.list_approvals(task_id)
        if approvals is None:
            raise HTTPException(status_code=404, detail="task not found")
        return approvals

    @app.get("/api/v1/tasks/{task_id}/approvals/{approval_id}", response_model=ApprovalView)
    def get_approval(task_id: UUID, approval_id: UUID):
        approval = registry.get_approval(task_id, approval_id)
        if approval is None:
            raise HTTPException(status_code=404, detail="approval not found")
        return approval

    @app.post("/api/v1/tasks/{task_id}/approvals/{approval_id}", response_model=ApprovalView)
    def decide_approval(task_id: UUID, approval_id: UUID, decision: ApprovalDecision):
        try:
            approval = registry.resolve_approval(task_id, approval_id, decision)
        except ApprovalNotFoundError:
            raise HTTPException(status_code=404, detail="approval not found") from None
        except ApprovalConflict:
            raise HTTPException(status_code=409, detail="approval conflict") from None
        if approval.state == ApprovalState.EXPIRED:
            raise HTTPException(status_code=409, detail="approval expired")
        return approval

    return app


def create_approval_demo_app() -> FastAPI:
    """Create an opt-in, simulated approval service for local demonstrations."""
    return create_app(executor=SimulatedApprovalExecutor())
