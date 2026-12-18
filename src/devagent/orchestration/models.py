
"""Domain models for multi-agent orchestration."""

from enum import Enum
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class AgentRole(str, Enum):
    PLANNER = "planner"
    CODER = "coder"
    REVIEWER = "reviewer"
    TESTER = "tester"


class TaskType(str, Enum):
    PLAN = "plan"
    CODE = "code"
    REVIEW = "review"
    TEST = "test"


AgentId = Annotated[
    str,
    Field(
        min_length=1,
        max_length=64,
        pattern=r"^[a-z][a-z0-9_-]*$",
    ),
]

ToolName = Annotated[
    str,
    Field(
        min_length=1,
        max_length=64,
        pattern=r"^[a-zA-Z_][a-zA-Z0-9_-]*$",
    ),
]


class AgentSpec(BaseModel):
    """Immutable configuration for a specialized agent."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    agent_id: AgentId
    role: AgentRole

    description: str = Field(
        min_length=1,
        max_length=1024,
    )

    instructions: str = Field(
        min_length=1,
        max_length=16384,
    )

    allowed_tools: tuple[ToolName, ...] = ()

    supported_task_types: tuple[TaskType, ...] = Field(
        min_length=1,
    )

    max_steps: int = Field(
        default=8,
        strict=True,
        gt=0,
    )

    token_budget: int = Field(
        default=12000,
        strict=True,
        gt=0,
    )

    @field_validator("description", "instructions")
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("text must not be empty")

        return value

    @field_validator(
        "allowed_tools",
        "supported_task_types",
    )
    @classmethod
    def reject_duplicates(cls, value):
        if len(set(value)) != len(value):
            raise ValueError(
                "duplicate entries are not allowed"
            )

        return value

    def supports(self, task_type: TaskType) -> bool:
        """Check whether the agent supports a task type."""

        return task_type in self.supported_task_types
