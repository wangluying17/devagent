"""FastAPI application factory for the DevAgent service."""

from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import (
    TrustedHostMiddleware,
)

from .config import ServiceConfig, WorkspaceError
from .executor import TaskExecutor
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
    RegistryFullError,
    TaskRegistry,
)


def create_app(
    workspace_root: str | Path | None = None,
    *,
    max_tasks: int = 128,
    executor: TaskExecutor | None = None,
    max_concurrency: int = 2,
    queue_capacity: int = 32,
) -> FastAPI:

    if workspace_root is None:

        config = ServiceConfig.from_env(
            max_tasks=max_tasks,
            max_concurrency=max_concurrency,
            queue_capacity=queue_capacity,
        )

    else:

        config = ServiceConfig(
            workspace_root=Path(workspace_root),
            max_tasks=max_tasks,
            max_concurrency=max_concurrency,
            queue_capacity=queue_capacity,
        )

    registry = TaskRegistry(
        max_tasks=config.max_tasks
    )

    manager = TaskManager(
        registry,
        executor,
        max_concurrency=config.max_concurrency,
        queue_capacity=config.queue_capacity,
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

    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=[
            "localhost",
            "127.0.0.1",
        ],
    )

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

    return app
