
"""Offline tests for the sequential workflow engine."""

import pytest

from pydantic import ValidationError

from devagent.orchestration import (
    ExecutionOutcome,
    PlanError,
    TaskDiagnostic,
    TaskExecutionResult,
    TaskSpec,
    TaskState,
    TaskStatus,
    TaskTransitionError,
    TaskType,
    WorkflowEngine,
    WorkflowPlan,
    WorkflowStatus,
    build_coding_plan,
    create_default_registry,
    transition_task,
)

from devagent.orchestration.state import (
    MAX_TASK_OUTPUT_CHARS,
)


def make_task(
    task_id,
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


def completed(output="task completed"):
    return TaskExecutionResult(
        outcome=ExecutionOutcome.COMPLETED,
        output=output,
    )


class FakeExecutor:

    def __init__(self, responses=None):
        self.responses = (
            responses
            if responses is not None
            else {}
        )

        self.calls = []

    def execute(self, request):

        self.calls.append(request)

        result = self.responses.get(
            request.task.task_id,
            completed(
                f"{request.task.task_id} completed"
            ),
        )

        if isinstance(result, BaseException):
            raise result

        return result


def make_engine(executor):
    return WorkflowEngine(
        registry=create_default_registry(),
        executor=executor,
    )


def running_state():

    state = TaskState(
        task_id="a",
    )

    state = transition_task(
        state,
        TaskStatus.READY,
    )

    return transition_task(
        state,
        TaskStatus.RUNNING,
    )


def test_initial_task_state():

    state = TaskState(
        task_id="a",
    )

    assert state.status is TaskStatus.PENDING
    assert state.attempts == 0
    assert state.output is None


def test_legal_state_transitions():

    initial = TaskState(
        task_id="a",
    )

    ready = transition_task(
        initial,
        TaskStatus.READY,
    )

    running = transition_task(
        ready,
        TaskStatus.RUNNING,
    )

    final = transition_task(
        running,
        TaskStatus.COMPLETED,
        output="verified result",
    )

    assert initial.status is TaskStatus.PENDING
    assert ready.attempts == 0
    assert running.attempts == 1
    assert final.attempts == 1
    assert final.status is TaskStatus.COMPLETED


def test_invalid_transition():

    state = TaskState(
        task_id="a",
    )

    with pytest.raises(TaskTransitionError):

        transition_task(
            state,
            TaskStatus.COMPLETED,
            output="invalid",
        )


def test_terminal_state_cannot_restart():

    final = transition_task(
        running_state(),
        TaskStatus.COMPLETED,
        output="done",
    )

    with pytest.raises(TaskTransitionError):

        transition_task(
            final,
            TaskStatus.RUNNING,
        )


@pytest.mark.parametrize(
    "status,diagnostic",
    [
        (
            TaskStatus.WAITING_APPROVAL,
            TaskDiagnostic.APPROVAL_REQUIRED,
        ),
        (
            TaskStatus.INTERRUPTED,
            TaskDiagnostic.EXECUTOR_INTERRUPTED,
        ),
    ],
)
def test_suspended_state_cannot_resume_implicitly(
    status,
    diagnostic,
):

    suspended = transition_task(
        running_state(),
        status,
        diagnostic=diagnostic,
    )

    with pytest.raises(TaskTransitionError):

        transition_task(
            suspended,
            TaskStatus.RUNNING,
        )


def test_completed_state_requires_output():

    with pytest.raises(ValidationError):

        TaskState(
            task_id="a",
            status=TaskStatus.COMPLETED,
            attempts=1,
        )


def test_unstarted_state_cannot_have_attempts():

    with pytest.raises(ValidationError):

        TaskState(
            task_id="a",
            attempts=1,
        )


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(
            {
                "outcome": "completed",
            },
            id="missing_output",
        ),
        pytest.param(
            {
                "outcome": "completed",
                "output": "   ",
            },
            id="blank_output",
        ),
        pytest.param(
            {
                "outcome": "failed",
                "output": "fake success",
            },
            id="failed_with_output",
        ),
        pytest.param(
            {
                "outcome": "waiting_approval",
                "output": "fake success",
            },
            id="approval_with_output",
        ),
        pytest.param(
            {
                "outcome": "completed",
                "output": "x" * (
                    MAX_TASK_OUTPUT_CHARS + 1
                ),
            },
            id="oversized_output",
        ),
        pytest.param(
            {
                "outcome": "unknown",
            },
            id="unknown_outcome",
        ),
    ],
)
def test_invalid_executor_result(values):

    with pytest.raises(ValidationError):

        TaskExecutionResult(
            **values
        )


def test_single_task_workflow():

    executor = FakeExecutor()

    result = make_engine(executor).run(
        make_plan(make_task("a"))
    )

    assert result.status is WorkflowStatus.COMPLETED
    assert result.dispatch_order == ("a",)
    assert result.completed_count == 1
    assert result.failed_count == 0

    assert (
        result.get_task("a").attempts
        == 1
    )


def test_linear_workflow():

    executor = FakeExecutor()

    result = make_engine(executor).run(
        make_plan(
            make_task("c", ("b",)),
            make_task("a"),
            make_task("b", ("a",)),
        )
    )

    assert result.status is WorkflowStatus.COMPLETED

    assert result.dispatch_order == (
        "a",
        "b",
        "c",
    )

    assert result.completed_count == 3

    assert executor.calls[0].dependencies == ()

    first_dependency = (
        executor.calls[1].dependencies[0]
    )

    assert first_dependency.task_id == "a"
    assert first_dependency.output == "a completed"

    assert (
        executor.calls[2].dependencies[0].task_id
        == "b"
    )


def test_diamond_workflow():

    executor = FakeExecutor()

    result = make_engine(executor).run(
        make_plan(
            make_task("d", ("b", "c")),
            make_task("c", ("a",)),
            make_task("b", ("a",)),
            make_task("a"),
        )
    )

    assert result.status is WorkflowStatus.COMPLETED

    assert result.dispatch_order == (
        "a",
        "b",
        "c",
        "d",
    )

    assert [
        dependency.task_id
        for dependency in executor.calls[-1].dependencies
    ] == [
        "b",
        "c",
    ]


def test_failed_dependency_blocks_task():

    executor = FakeExecutor(
        responses={
            "a": TaskExecutionResult(
                outcome=ExecutionOutcome.FAILED,
            ),
        }
    )

    result = make_engine(executor).run(
        make_plan(
            make_task("a"),
            make_task("b", ("a",)),
            make_task("c", ("b",)),
        )
    )

    assert result.status is WorkflowStatus.FAILED

    assert result.dispatch_order == ("a",)

    assert (
        result.get_task("a").status
        is TaskStatus.FAILED
    )

    assert (
        result.get_task("b").status
        is TaskStatus.BLOCKED
    )

    assert (
        result.get_task("c").status
        is TaskStatus.BLOCKED
    )

    assert result.failed_count == 1
    assert result.blocked_count == 2

    assert (
        result.get_task("b").attempts
        == 0
    )


def test_independent_branch_continues():

    executor = FakeExecutor(
        responses={
            "a": TaskExecutionResult(
                outcome=ExecutionOutcome.FAILED,
            ),
        }
    )

    result = make_engine(executor).run(
        make_plan(
            make_task("a"),
            make_task("b", ("a",)),
            make_task("independent"),
        )
    )

    assert result.status is WorkflowStatus.FAILED

    assert result.dispatch_order == (
        "a",
        "independent",
    )

    assert (
        result.get_task("independent").status
        is TaskStatus.COMPLETED
    )

    assert result.blocked_count == 1


def test_waiting_approval_stops_dispatch():

    executor = FakeExecutor(
        responses={
            "a": TaskExecutionResult(
                outcome=(
                    ExecutionOutcome.WAITING_APPROVAL
                ),
            ),
        }
    )

    result = make_engine(executor).run(
        make_plan(
            make_task("a"),
            make_task("b", ("a",)),
            make_task("independent"),
        )
    )

    assert (
        result.status
        is WorkflowStatus.WAITING_APPROVAL
    )

    assert result.dispatch_order == ("a",)

    assert (
        result.get_task("a").status
        is TaskStatus.WAITING_APPROVAL
    )

    assert (
        result.get_task("b").status
        is TaskStatus.PENDING
    )

    assert (
        result.get_task("independent").status
        is TaskStatus.PENDING
    )


def test_reported_interruption_stops_dispatch():

    executor = FakeExecutor(
        responses={
            "a": TaskExecutionResult(
                outcome=ExecutionOutcome.INTERRUPTED,
            ),
        }
    )

    result = make_engine(executor).run(
        make_plan(
            make_task("a"),
            make_task("b"),
        )
    )

    assert result.status is WorkflowStatus.INTERRUPTED
    assert result.dispatch_order == ("a",)

    assert (
        result.get_task("a").diagnostic
        is TaskDiagnostic.EXECUTOR_INTERRUPTED
    )


def test_executor_exception_is_not_retried():

    executor = FakeExecutor(
        responses={
            "a": RuntimeError(
                "synthetic internal error"
            ),
        }
    )

    result = make_engine(executor).run(
        make_plan(
            make_task(
                "a",
                max_attempts=3,
            ),
            make_task("b"),
        )
    )

    assert result.status is WorkflowStatus.INTERRUPTED
    assert result.dispatch_order == ("a",)

    state = result.get_task("a")

    assert state.attempts == 1
    assert state.output is None

    assert (
        state.diagnostic
        is TaskDiagnostic.EXECUTOR_EXCEPTION
    )


def test_keyboard_interrupt():

    executor = FakeExecutor(
        responses={
            "a": KeyboardInterrupt(),
        }
    )

    result = make_engine(executor).run(
        make_plan(
            make_task("a"),
            make_task("b"),
        )
    )

    assert result.status is WorkflowStatus.INTERRUPTED
    assert result.dispatch_order == ("a",)


def test_invalid_executor_response_type():

    executor = FakeExecutor(
        responses={
            "a": {
                "outcome": "completed",
            },
        }
    )

    result = make_engine(executor).run(
        make_plan(make_task("a"))
    )

    assert result.status is WorkflowStatus.INTERRUPTED

    assert (
        result.get_task("a").diagnostic
        is TaskDiagnostic.INVALID_EXECUTOR_RESULT
    )


def test_executor_result_is_revalidated():

    invalid = completed().model_copy(
        update={"output": None}
    )

    executor = FakeExecutor(
        responses={
            "a": invalid,
        }
    )

    result = make_engine(executor).run(
        make_plan(make_task("a"))
    )

    assert result.status is WorkflowStatus.INTERRUPTED

    assert (
        result.get_task("a").diagnostic
        is TaskDiagnostic.INVALID_EXECUTOR_RESULT
    )


def test_invalid_plan_has_no_execution():

    executor = FakeExecutor()

    with pytest.raises(PlanError):

        make_engine(executor).run(
            make_plan(
                make_task(
                    "a",
                    agent_id="missing",
                )
            )
        )

    assert executor.calls == []


def test_transition_history():

    executor = FakeExecutor()

    result = make_engine(executor).run(
        make_plan(make_task("a"))
    )

    assert [
        (
            event.previous,
            event.current,
        )
        for event in result.transitions
    ] == [
        (
            TaskStatus.PENDING,
            TaskStatus.READY,
        ),
        (
            TaskStatus.READY,
            TaskStatus.RUNNING,
        ),
        (
            TaskStatus.RUNNING,
            TaskStatus.COMPLETED,
        ),
    ]


def test_default_coding_workflow():

    registry = create_default_registry()

    graph = build_coding_plan(
        "fix a bug",
        registry,
    )

    executor = FakeExecutor()

    engine = WorkflowEngine(
        registry,
        executor,
    )

    result = engine.run(graph.plan)

    assert result.status is WorkflowStatus.COMPLETED

    assert result.dispatch_order == (
        "plan",
        "propose",
        "review",
        "test-plan",
    )

    assert [
        request.agent.agent_id
        for request in executor.calls
    ] == [
        "planner",
        "coder",
        "reviewer",
        "tester",
    ]

    assert all(
        request.goal == "fix a bug"
        for request in executor.calls
    )

    assert result.completed_count == 4
