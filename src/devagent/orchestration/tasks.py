
"""Immutable task and workflow planning models."""

from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from devagent.orchestration.models import (
    AgentId,
    TaskType,
)


MAX_TASKS = 64
MAX_TASK_ATTEMPTS = 5

TaskId = Annotated[
    str,
    Field(
        min_length=1,
        max_length=64,
        pattern=r"^[a-z][a-z0-9_-]*$",
    ),
]

AcceptanceCriterion = Annotated[
    str,
    Field(
        min_length=1,
        max_length=1024,
    ),
]


class TaskSpec(BaseModel):
    """Immutable specification of a workflow task."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    task_id: TaskId
    agent_id: AgentId
    task_type: TaskType

    description: str = Field(
        min_length=1,
        max_length=4096,
    )

    depends_on: tuple[TaskId, ...] = Field(
        default=(),
        max_length=MAX_TASKS - 1,
    )

    acceptance_criteria: tuple[
        AcceptanceCriterion, ...
    ] = Field(
        min_length=1,
        max_length=16,
    )

    max_attempts: int = Field(
        default=1,
        strict=True,
        ge=1,
        le=MAX_TASK_ATTEMPTS,
    )

    @field_validator("description")
    @classmethod
    def validate_description(cls, value):
        value = value.strip()

        if not value:
            raise ValueError(
                "task description must not be empty"
            )

        return value

    @field_validator("depends_on")
    @classmethod
    def validate_dependencies(cls, value):
        if len(set(value)) != len(value):
            raise ValueError(
                "duplicate task dependencies"
            )

        return value

    @field_validator("acceptance_criteria")
    @classmethod
    def validate_criteria(cls, value):
        criteria = tuple(
            item.strip()
            for item in value
        )

        if any(not item for item in criteria):
            raise ValueError(
                "acceptance criteria must not be empty"
            )

        if len(set(criteria)) != len(criteria):
            raise ValueError(
                "duplicate acceptance criteria"
            )

        return criteria


class WorkflowPlan(BaseModel):
    """Declarative workflow plan before execution."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    goal: str = Field(
        min_length=1,
        max_length=8000,
    )

    tasks: tuple[TaskSpec, ...] = Field(
        min_length=1,
        max_length=MAX_TASKS,
    )

    @field_validator("goal")
    @classmethod
    def validate_goal(cls, value):
        value = value.strip()

        if not value:
            raise ValueError(
                "workflow goal must not be empty"
            )

        return value
