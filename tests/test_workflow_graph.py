
"""Tests for workflow planning and dependency graphs."""

import json

import pytest
from pydantic import ValidationError

from devagent.orchestration import (
    GraphError,
    PlanError,
    TaskGraph,
    TaskSpec,
    TaskType,
    WorkflowPlan,
    build_coding_plan,
    create_default_registry,
    parse_plan,
    validate_plan,
)

from devagent.orchestration.planner import (
    MAX_PLAN_BYTES,
)

from devagent.orchestration.tasks import (
    MAX_TASKS,
)


def make_task(
    task_id="task-a",
    depends_on=(),
    **updates,
):
    values = {
        "task_id": task_id,
        "agent_id": "planner",
        "task_type": TaskType.PLAN,
        "description": "analyze requirements",
        "depends_on": depends_on,
        "acceptance_criteria": (
            "produce a plan",
        ),
    }

    values.update(updates)

    return TaskSpec(**values)


def make_plan(*tasks):
    return WorkflowPlan(
        goal="test workflow",
        tasks=tasks,
    )


def make_diamond():
    return TaskGraph(
        make_plan(
            make_task(
                "d",
                depends_on=("b", "c"),
            ),
            make_task(
                "c",
                depends_on=("a",),
            ),
            make_task(
                "b",
                depends_on=("a",),
            ),
            make_task("a"),
        )
    )


def test_task_model():
    task = make_task()

    assert task.task_id == "task-a"
    assert task.max_attempts == 1
    assert task.depends_on == ()


def test_task_immutable():
    task = make_task()

    with pytest.raises(ValidationError):
        task.max_attempts = 3


def test_workflow_json_roundtrip():
    original = make_plan(
        make_task("a"),
        make_task("b", ("a",)),
    )

    restored = WorkflowPlan.model_validate_json(
        original.model_dump_json()
    )

    assert restored == original


@pytest.mark.parametrize(
    "updates",
    [
        pytest.param(
            {"task_id": ""},
            id="empty_id",
        ),
        pytest.param(
            {"task_id": "../task"},
            id="invalid_id",
        ),
        pytest.param(
            {"description": "   "},
            id="empty_description",
        ),
        pytest.param(
            {"acceptance_criteria": ()},
            id="missing_criteria",
        ),
        pytest.param(
            {"acceptance_criteria": (" ",)},
            id="blank_criterion",
        ),
        pytest.param(
            {
                "acceptance_criteria": (
                    "same",
                    "same",
                ),
            },
            id="duplicate_criteria",
        ),
        pytest.param(
            {
                "depends_on": (
                    "task-b",
                    "task-b",
                ),
            },
            id="duplicate_dependencies",
        ),
        pytest.param(
            {"max_attempts": 0},
            id="zero_attempts",
        ),
        pytest.param(
            {"max_attempts": 6},
            id="excessive_attempts",
        ),
        pytest.param(
            {"max_attempts": True},
            id="boolean_attempts",
        ),
        pytest.param(
            {"max_attempts": "2"},
            id="string_attempts",
        ),
    ],
)
def test_invalid_task(updates):
    with pytest.raises(ValidationError):
        make_task(**updates)


def test_empty_workflow():
    with pytest.raises(ValidationError):
        make_plan()


def test_workflow_task_limit():
    tasks = tuple(
        make_task(f"task-{index}")
        for index in range(MAX_TASKS + 1)
    )

    with pytest.raises(ValidationError):
        make_plan(*tasks)


def test_duplicate_task_identifiers():
    with pytest.raises(
        GraphError,
        match="duplicate task",
    ):
        TaskGraph(
            make_plan(
                make_task("a"),
                make_task("a"),
            )
        )


def test_missing_dependency():
    with pytest.raises(
        GraphError,
        match="unknown dependency",
    ):
        TaskGraph(
            make_plan(
                make_task("a", ("missing",)),
            )
        )


def test_self_dependency():
    with pytest.raises(
        GraphError,
        match="self dependency",
    ):
        TaskGraph(
            make_plan(
                make_task("a", ("a",)),
            )
        )


def test_two_task_cycle():
    with pytest.raises(
        GraphError,
        match="cycle",
    ):
        TaskGraph(
            make_plan(
                make_task("a", ("b",)),
                make_task("b", ("a",)),
            )
        )


def test_multiple_task_cycle():
    with pytest.raises(
        GraphError,
        match="cycle",
    ):
        TaskGraph(
            make_plan(
                make_task("a", ("c",)),
                make_task("b", ("a",)),
                make_task("c", ("b",)),
            )
        )


def test_cycle_with_independent_task():
    with pytest.raises(
        GraphError,
        match="cycle",
    ):
        TaskGraph(
            make_plan(
                make_task("independent"),
                make_task("a", ("b",)),
                make_task("b", ("a",)),
            )
        )


def test_single_task():
    graph = TaskGraph(
        make_plan(make_task("a"))
    )

    assert len(graph) == 1
    assert graph.topological_order() == ("a",)


def test_linear_dependencies():
    graph = TaskGraph(
        make_plan(
            make_task("c", ("b",)),
            make_task("a"),
            make_task("b", ("a",)),
        )
    )

    assert graph.topological_order() == (
        "a",
        "b",
        "c",
    )


def test_independent_tasks():
    graph = TaskGraph(
        make_plan(
            make_task("c"),
            make_task("a"),
            make_task("b"),
        )
    )

    assert graph.topological_order() == (
        "a",
        "b",
        "c",
    )

    assert graph.ready_tasks() == (
        "a",
        "b",
        "c",
    )


def test_diamond_topological_order():
    graph = make_diamond()

    assert graph.topological_order() == (
        "a",
        "b",
        "c",
        "d",
    )


def test_initial_ready_tasks():
    graph = make_diamond()

    assert graph.ready_tasks() == ("a",)


def test_parallel_ready_tasks():
    graph = make_diamond()

    assert graph.ready_tasks(
        completed=("a",)
    ) == ("b", "c")


def test_partial_dependency_completion():
    graph = make_diamond()

    assert graph.ready_tasks(
        completed=("a", "b")
    ) == ("c",)


def test_all_dependencies_completed():
    graph = make_diamond()

    assert graph.ready_tasks(
        completed=("a", "b", "c")
    ) == ("d",)


def test_all_tasks_completed():
    graph = make_diamond()

    assert graph.ready_tasks(
        completed=("a", "b", "c", "d")
    ) == ()


def test_unknown_completed_task():
    graph = make_diamond()

    with pytest.raises(
        GraphError,
        match="unknown completed",
    ):
        graph.ready_tasks(
            completed=("missing",)
        )


def test_inconsistent_completion():
    graph = make_diamond()

    with pytest.raises(
        GraphError,
        match="incomplete dependencies",
    ):
        graph.ready_tasks(
            completed=("b",)
        )


def test_invalid_completed_collection():
    graph = make_diamond()

    with pytest.raises(GraphError):
        graph.ready_tasks(
            completed="a"
        )


def test_missing_task_lookup():
    graph = make_diamond()

    with pytest.raises(GraphError):
        graph.get("missing")


def test_graph_revalidates_plan():
    valid = make_plan(
        make_task("a")
    )

    invalid = valid.model_copy(
        update={"tasks": ()}
    )

    with pytest.raises(ValidationError):
        TaskGraph(invalid)


def test_valid_agent_assignment():
    registry = create_default_registry()

    graph = validate_plan(
        make_plan(make_task("a")),
        registry,
    )

    assert graph.get("a").agent_id == "planner"


def test_unknown_agent_assignment():
    registry = create_default_registry()

    with pytest.raises(
        PlanError,
        match="unknown agent",
    ):
        validate_plan(
            make_plan(
                make_task(
                    "a",
                    agent_id="missing",
                )
            ),
            registry,
        )


def test_unsupported_task_assignment():
    registry = create_default_registry()

    with pytest.raises(
        PlanError,
        match="does not support task type",
    ):
        validate_plan(
            make_plan(
                make_task(
                    "a",
                    agent_id="coder",
                )
            ),
            registry,
        )


def test_parse_valid_plan():
    registry = create_default_registry()

    response = json.dumps(
        {
            "tasks": [
                make_task("a").model_dump(
                    mode="json"
                ),
            ]
        }
    )

    graph = parse_plan(
        response,
        goal="original user goal",
        registry=registry,
    )

    assert graph.plan.goal == "original user goal"
    assert graph.topological_order() == ("a",)


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(
            "not json",
            id="invalid_json",
        ),
        pytest.param(
            "[]",
            id="array_root",
        ),
        pytest.param(
            "{}",
            id="missing_tasks",
        ),
        pytest.param(
            '{"tasks":[]}',
            id="empty_tasks",
        ),
        pytest.param(
            '{"tasks":[],"tasks":[]}',
            id="duplicate_keys",
        ),
        pytest.param(
            '{"tasks":[],"goal":"replacement"}',
            id="goal_override",
        ),
        pytest.param(
            '{"tasks":NaN}',
            id="non_finite_value",
        ),
        pytest.param(
            '{"tasks":[{}]}',
            id="invalid_task",
        ),
        pytest.param(
            "```json\n{}\n```",
            id="markdown_wrapped_json",
        ),
    ],
)
def test_invalid_plan_response(response):
    registry = create_default_registry()

    with pytest.raises(PlanError):
        parse_plan(
            response,
            goal="original goal",
            registry=registry,
        )


def test_oversized_plan_response():
    registry = create_default_registry()

    with pytest.raises(
        PlanError,
        match="size limit",
    ):
        parse_plan(
            "x" * (MAX_PLAN_BYTES + 1),
            goal="original goal",
            registry=registry,
        )


def test_utf8_plan_size_limit():
    registry = create_default_registry()

    response = "你" * (MAX_PLAN_BYTES // 2)

    with pytest.raises(
        PlanError,
        match="size limit",
    ):
        parse_plan(
            response,
            goal="original goal",
            registry=registry,
        )


def test_excessive_json_nesting():
    registry = create_default_registry()

    response = (
        "[" * 2000
        + "0"
        + "]" * 2000
    )

    with pytest.raises(PlanError):
        parse_plan(
            response,
            goal="original goal",
            registry=registry,
        )


def test_default_coding_plan():
    registry = create_default_registry()

    graph = build_coding_plan(
        "fix calculator bug",
        registry,
    )

    assert len(graph) == 4

    assert graph.topological_order() == (
        "plan",
        "propose",
        "review",
        "test-plan",
    )

    assert graph.ready_tasks() == (
        "plan",
    )

    assert (
        graph.get("propose").agent_id
        == "coder"
    )

    assert (
        graph.get("review").agent_id
        == "reviewer"
    )

    assert (
        graph.get("test-plan").agent_id
        == "tester"
    )

    assert (
        graph.plan.goal
        == "fix calculator bug"
    )
