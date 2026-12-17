
"""Workflow plan parsing and validation."""

import json

from pydantic import ValidationError

from devagent.orchestration.graph import (
    GraphError,
    TaskGraph,
)

from devagent.orchestration.models import (
    TaskType,
)

from devagent.orchestration.registry import (
    AgentNotFoundError,
    AgentRegistry,
)

from devagent.orchestration.tasks import (
    TaskSpec,
    WorkflowPlan,
)


MAX_PLAN_BYTES = 128 * 1024


class PlanError(ValueError):
    """Invalid or unsupported workflow plan."""


def validate_plan(
    plan: WorkflowPlan,
    registry: AgentRegistry,
) -> TaskGraph:
    """Validate dependencies and agent assignments."""

    try:
        graph = TaskGraph(plan)

    except GraphError as error:
        raise PlanError(str(error)) from None

    except ValidationError:
        raise PlanError(
            "invalid workflow data"
        ) from None

    for task in graph.plan.tasks:

        try:
            agent = registry.get(
                task.agent_id
            )

        except AgentNotFoundError:
            raise PlanError(
                f"unknown agent for task: "
                f"{task.task_id}"
            ) from None

        if not agent.supports(task.task_type):
            raise PlanError(
                f"agent does not support task type: "
                f"{task.task_id}"
            )

    return graph


def _unique_object(pairs):
    """Reject duplicate JSON object keys."""

    result = {}

    for key, value in pairs:

        if key in result:
            raise PlanError(
                "duplicate JSON key"
            )

        result[key] = value

    return result


def _reject_constant(value):
    raise PlanError(
        "non-finite JSON value"
    )


def parse_plan(
    response: str,
    *,
    goal: str,
    registry: AgentRegistry,
) -> TaskGraph:
    """Parse an untrusted structured task proposal."""

    if not isinstance(response, str):
        raise PlanError(
            "plan response must be text"
        )

    if len(response) > MAX_PLAN_BYTES:
        raise PlanError(
            "plan response exceeds size limit"
        )

    try:
        size = len(
            response.encode("utf-8")
        )

    except UnicodeError:
        raise PlanError(
            "invalid plan encoding"
        ) from None

    if size > MAX_PLAN_BYTES:
        raise PlanError(
            "plan response exceeds size limit"
        )

    try:
        data = json.loads(
            response,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )

    except PlanError:
        raise

    except (ValueError, RecursionError):
        raise PlanError(
            "invalid plan JSON"
        ) from None

    if (
        not isinstance(data, dict)
        or set(data) != {"tasks"}
    ):
        raise PlanError(
            "expected a JSON object containing tasks"
        )

    # preserve the original goal supplied by the caller
    try:
        plan = WorkflowPlan.model_validate(
            {
                "goal": goal,
                "tasks": data["tasks"],
            }
        )

    except ValidationError:
        raise PlanError(
            "invalid task data"
        ) from None

    return validate_plan(
        plan,
        registry,
    )


def build_coding_plan(
    goal: str,
    registry: AgentRegistry,
) -> TaskGraph:
    """Build an offline coding preparation workflow."""

    plan = WorkflowPlan(
        goal=goal,
        tasks=(
            TaskSpec(
                task_id="plan",
                agent_id="planner",
                task_type=TaskType.PLAN,
                description=(
                    "Analyze the original coding task "
                    "and identify implementation requirements."
                ),
                acceptance_criteria=(
                    "Identify relevant requirements.",
                    "Define acceptance criteria.",
                ),
            ),
            TaskSpec(
                task_id="propose",
                agent_id="coder",
                task_type=TaskType.CODE,
                description=(
                    "Generate a structured source proposal "
                    "without modifying the workspace."
                ),
                depends_on=("plan",),
                acceptance_criteria=(
                    "Provide a candidate source proposal.",
                    "Preserve unrelated behavior.",
                ),
            ),
            TaskSpec(
                task_id="review",
                agent_id="reviewer",
                task_type=TaskType.REVIEW,
                description=(
                    "Review the proposed changes "
                    "for correctness and security risks."
                ),
                depends_on=("propose",),
                acceptance_criteria=(
                    "Report correctness concerns.",
                    "Identify potential regressions.",
                ),
            ),
            TaskSpec(
                task_id="test-plan",
                agent_id="tester",
                task_type=TaskType.TEST,
                description=(
                    "Prepare a regression verification plan. "
                    "Do not execute tests or claim that "
                    "a repair has been verified."
                ),
                depends_on=("review",),
                acceptance_criteria=(
                    "Identify relevant regression tests.",
                    "Distinguish planned verification "
                    "from executed verification.",
                ),
            ),
        ),
    )

    return validate_plan(
        plan,
        registry,
    )
