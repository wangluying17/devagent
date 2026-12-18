"""Offline smoke test for parallel orchestration."""

from threading import Barrier

from devagent.orchestration import (
    ExecutionOutcome,
    ParallelWorkflowEngine,
    TaskExecutionResult,
    TaskSpec,
    TaskType,
    WorkflowPlan,
    WorkflowStatus,
    create_default_registry,
)


def main():

    barrier = Barrier(2, timeout=5)

    class FakeExecutor:

        def __init__(self, budget):

            self.budget = budget

        def execute(self, request):

            call_number = self.budget.reserve()

            task_id = request.task.task_id

            print(
                "Started:",
                task_id,
                "| model slot:",
                call_number,
                flush=True,
            )

            if task_id in {
                "analyze",
                "risk-review",
            }:

                barrier.wait()

            else:

                print(
                    "Dependency evidence:",
                    [
                        item.reference.producer_task_id
                        for item in request.context.selected
                    ],
                )

            return TaskExecutionResult(
                outcome=ExecutionOutcome.COMPLETED,
                output=f"{task_id} completed",
            )

    plan = WorkflowPlan(
        goal="Review calculator addition defect",
        tasks=(
            TaskSpec(
                task_id="analyze",
                agent_id="planner",
                task_type=TaskType.PLAN,
                description="Analyze source code",
                acceptance_criteria=(
                    "Identify root cause",
                ),
            ),
            TaskSpec(
                task_id="risk-review",
                agent_id="reviewer",
                task_type=TaskType.REVIEW,
                description="Analyze regression risks",
                acceptance_criteria=(
                    "Identify potential risks",
                ),
            ),
            TaskSpec(
                task_id="summary",
                agent_id="reviewer",
                task_type=TaskType.REVIEW,
                depends_on=(
                    "analyze",
                    "risk-review",
                ),
                description="Summarize both results",
                acceptance_criteria=(
                    "Include both dependency results",
                ),
            ),
        ),
    )

    engine = ParallelWorkflowEngine(
        create_default_registry(),
        FakeExecutor,
        max_workers=2,
        max_model_calls=5,
        read_only=True,
    )

    result = engine.run(plan)

    print("\n=== Parallel Workflow ===")
    print("Workflow ID:", result.workflow_id)
    print("Status:", result.status.value)
    print("Dispatch order:", result.dispatch_order)
    print("Completed:", result.completed_count)
    print("Messages:", len(result.messages))
    print("Artifacts:", len(result.artifacts))

    print("\n=== Global Budget ===")

    for name, value in result.budget.items():
        print(f"{name}: {value}")

    assert result.status is WorkflowStatus.COMPLETED
    assert result.completed_count == 3

    assert (
        result.budget["attempted_model_calls"]
        == 3
    )

    assert (
        result.budget["remaining_model_calls"]
        == 2
    )

    print("\nPASS: parallel workflow verified")


if __name__ == "__main__":

    main()