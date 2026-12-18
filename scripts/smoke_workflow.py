from devagent.orchestration import (
    create_default_registry,
    build_coding_plan,
    WorkflowEngine,
    WorkflowStatus,
    TaskExecutionResult,
    ExecutionOutcome,
)


class FakeExecutor:

    def execute(self, request):
        print(
            f"{request.task.task_id}: "
            f"{request.agent.agent_id}"
        )

        return TaskExecutionResult(
            outcome=ExecutionOutcome.COMPLETED,
            output=f"{request.task.task_id} completed",
        )


def main():
    registry = create_default_registry()

    graph = build_coding_plan(
        "Fix calculator addition bug",
        registry,
    )

    engine = WorkflowEngine(
        registry=registry,
        executor=FakeExecutor(),
    )

    result = engine.run(graph.plan)

    print("Status:", result.status.value)
    print("Dispatch order:", result.dispatch_order)
    print("Completed:", result.completed_count)

    assert result.status is WorkflowStatus.COMPLETED
    assert result.completed_count == 4

    print("PASS: sequential workflow engine")


if __name__ == "__main__":
    main()