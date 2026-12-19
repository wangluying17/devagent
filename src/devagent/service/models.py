"""Request and response models for agent service tasks."""

from enum import Enum
from typing import Literal
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    CANCELLATION_REQUESTED = "cancellation_requested"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


class TaskCreate(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    task: str = Field(
        min_length=1,
        max_length=4096,
    )

    kind: Literal["repair"] = "repair"

    workspace: str = Field(
        default=".",
        min_length=1,
        max_length=1024,
    )

    editable_files: list[str] = Field(
        min_length=1,
        max_length=10,
    )

    strategy: Literal["single", "multi"] = "single"

    max_attempts: int = Field(
        default=3,
        ge=1,
        le=5,
    )

    max_model_calls: int | None = Field(
        default=None,
        ge=1,
        le=16,
    )

    @model_validator(mode="after")
    def validate_task(self):

        if not self.task.strip():
            raise ValueError("task must not be empty")

        if len(self.task.encode("utf-8")) > 4096:
            raise ValueError("task is too large")

        if len(set(self.editable_files)) != len(
            self.editable_files
        ):
            raise ValueError(
                "editable files must be unique"
            )

        if (
            self.strategy == "single"
            and self.max_model_calls is not None
        ):
            raise ValueError(
                "max_model_calls requires multi strategy"
            )

        return self

    @property
    def model_call_limit(self) -> int:

        if self.strategy == "single":
            return self.max_attempts

        if self.max_model_calls is not None:
            return self.max_model_calls

        return 3 * self.max_attempts + 1


class TaskSummary(BaseModel):

    model_config = ConfigDict(
        frozen=True,
    )

    task_id: UUID
    kind: Literal["repair"]
    status: TaskStatus
    strategy: Literal["single", "multi"]
    model_call_limit: int
    created_at: AwareDatetime
    started_at: AwareDatetime | None = None
    finished_at: AwareDatetime | None = None
    result_status: Literal["completed", "failed", "cancelled", "interrupted"] | None = None
    diagnostic_code: Literal[
        "simulated", "executor_failed", "executor_exception", "invalid_outcome",
        "cancelled_before_start", "cancelled_by_executor", "shutdown_cancelled",
    ] | None = None


class HealthResponse(BaseModel):

    status: str = "ok"
    execution_enabled: bool = False
    execution_mode: Literal["disabled", "simulated"] = "disabled"
