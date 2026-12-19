"""FastAPI application factory for the DevAgent service."""

from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import (
    TrustedHostMiddleware,
)

from .config import ServiceConfig, WorkspaceError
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
) -> FastAPI:

    if workspace_root is None:

        config = ServiceConfig.from_env()

    else:

        config = ServiceConfig(
            workspace_root=Path(workspace_root),
            max_tasks=max_tasks,
        )

    registry = TaskRegistry(
        max_tasks=config.max_tasks
    )

    app = FastAPI(
        title="DevAgent API",
        version="1.0.0",
        description=(
            "Local agent task management API. "
            "Background execution is not yet enabled."
        ),
    )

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

        return HealthResponse()

    @app.post(
        "/api/v1/tasks",
        response_model=TaskSummary,
        status_code=201,
    )
    def create_task(request: TaskCreate):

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

            return registry.create(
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

    return app