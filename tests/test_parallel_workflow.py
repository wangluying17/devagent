from threading import Barrier
from types import SimpleNamespace

import pytest

from devagent.orchestration import (
    ExecutionOutcome,
    ParallelWorkflowEngine,
    TaskExecutionResult,
    TaskSpec,
    TaskStatus,
    TaskType,
    WorkflowPlan,
    WorkflowStatus,
    create_default_registry,
)


def make_task(
    task_id,
    *,
    agent_id="planner",
    task_type=TaskType.PLAN,
    depends_on=(),
):

    return TaskSpec(
        task_id=task_id,
        agent_id=agent_id,
        task_type=task_type,
        description=f"Execute {task_id}",
        acceptance_criteria=(
            "Return a bounded result",
        ),
        depends_on=depends_on,
    )


def make_plan():

    return WorkflowPlan(
        goal="Analyze a source file",
        tasks=(
            make_task("a"),
            make_task("b"),
            make_task(
                "c",
                agent_id="reviewer",
                task_type=TaskType.REVIEW,
                depends_on=("a", "b"),
            ),
        ),
    )


def completed(output):

    return TaskExecutionResult(
        outcome=ExecutionOutcome.COMPLETED,
        output=output,
    )


def create_engine(factory, **kwargs):

    return ParallelWorkflowEngine(
        create_default_registry(),
        factory,
        read_only=True,
        **kwargs,
    )


def test_independent_tasks_run_concurrently():

    barrier = Barrier(2, timeout=5)

    def factory(budget):

        def execute(request):

            budget.reserve()

            task_id = request.task.task_id

            if task_id in {"a", "b"}:

                barrier.wait()

            else:

                evidence = {
                    item.reference.producer_task_id:
                    item.content
                    for item in request.context.selected
                }

                assert evidence == {
                    "a": "result-a",
                    "b": "result-b",
                }

            return completed(
                f"result-{task_id}"
            )

        return SimpleNamespace(
            execute=execute
        )

    engine = create_engine(
        factory,
        max_workers=2,
        max_model_calls=3,
    )

    result = engine.run(make_plan())

    assert result.status is WorkflowStatus.COMPLETED
    assert result.dispatch_order == ("a", "b", "c")
    assert result.completed_count == 3

    assert len(result.artifacts) == 3
    assert len(result.messages) == 2

    assert (
        result.budget["attempted_model_calls"]
        == 3
    )


def test_dependency_failure_blocks_child():

    def factory(budget):

        def execute(request):

            if request.task.task_id == "a":

                return TaskExecutionResult(
                    outcome=ExecutionOutcome.FAILED,
                )

            return completed("success")

        return SimpleNamespace(
            execute=execute
        )

    result = create_engine(
        factory
    ).run(make_plan())

    assert result.status is WorkflowStatus.FAILED

    assert (
        result.get_task("a").status
        is TaskStatus.FAILED
    )

    assert (
        result.get_task("b").status
        is TaskStatus.COMPLETED
    )

    assert (
        result.get_task("c").status
        is TaskStatus.BLOCKED
    )

    assert result.dispatch_order == ("a", "b")


def test_budget_exhaustion():

    def factory(budget):

        def execute(request):

            budget.reserve()

            return completed("success")

        return SimpleNamespace(
            execute=execute
        )

    result = create_engine(
        factory,
        max_workers=2,
        max_model_calls=1,
    ).run(make_plan())

    assert result.status is WorkflowStatus.INTERRUPTED

    assert (
        result.diagnostic
        == "model_call_budget_exhausted"
    )

    assert (
        result.budget["attempted_model_calls"]
        == 1
    )

    assert (
        result.get_task("c").status
        is TaskStatus.CANCELLED
    )

    assert "c" not in result.dispatch_order


def test_approval_wait_stops_new_batch():

    def factory(budget):

        def execute(request):

            if request.task.task_id == "a":

                return TaskExecutionResult(
                    outcome=(
                        ExecutionOutcome.WAITING_APPROVAL
                    ),
                )

            return completed("success")

        return SimpleNamespace(
            execute=execute
        )

    result = create_engine(
        factory
    ).run(make_plan())

    assert (
        result.status
        is WorkflowStatus.WAITING_APPROVAL
    )

    assert (
        result.get_task("b").status
        is TaskStatus.COMPLETED
    )

    assert (
        result.get_task("c").status
        is TaskStatus.CANCELLED
    )


def test_worker_exception_interrupts():

    def factory(budget):

        def execute(request):

            if request.task.task_id == "a":
                raise RuntimeError("synthetic failure")

            return completed("success")

        return SimpleNamespace(
            execute=execute
        )

    result = create_engine(
        factory
    ).run(make_plan())

    assert result.status is WorkflowStatus.INTERRUPTED
    assert result.diagnostic == "executor_exception"

    assert (
        result.get_task("b").status
        is TaskStatus.COMPLETED
    )

    assert (
        result.get_task("c").status
        is TaskStatus.CANCELLED
    )


def test_invalid_executor_response():

    def factory(budget):

        return SimpleNamespace(
            execute=lambda request: "invalid"
        )

    result = create_engine(
        factory
    ).run(make_plan())

    assert result.status is WorkflowStatus.INTERRUPTED

    assert (
        result.diagnostic
        == "invalid_executor_result"
    )


def test_missing_read_only_consent():

    with pytest.raises(ValueError):

        ParallelWorkflowEngine(
            create_default_registry(),
            lambda budget: None,
        )


def test_mutating_task_type_rejected():

    plan = WorkflowPlan(
        goal="Generate a code change",
        tasks=(
            make_task(
                "write",
                agent_id="coder",
                task_type=TaskType.CODE,
            ),
        ),
    )

    def factory(budget):

        pytest.fail(
            "executor must not be created"
        )

    engine = create_engine(factory)

    with pytest.raises(ValueError):

        engine.run(plan)


@pytest.mark.parametrize(
    "workers",
    [0, -1, 9, True, 1.5],
)
def test_invalid_worker_count(workers):

    with pytest.raises(ValueError):

        create_engine(
            lambda budget: None,
            max_workers=workers,
        )


def test_engine_cannot_be_reused():

    def factory(budget):

        return SimpleNamespace(
            execute=lambda request: completed(
                "success"
            )
        )

    engine = create_engine(factory)

    engine.run(make_plan())

    with pytest.raises(RuntimeError):

        engine.run(make_plan())


def test_dependency_evidence_budget():

    def factory(budget):

        return SimpleNamespace(
            execute=lambda request: completed(
                "bounded evidence"
            )
        )

    result = create_engine(
        factory,
        max_evidence_bytes=1,
    ).run(make_plan())

    assert result.status is WorkflowStatus.INTERRUPTED

    assert (
        result.diagnostic
        == "dependency_context_unavailable"
    )

    assert "c" not in result.dispatch_order