
"""Offline smoke test for agent communication."""

from devagent.orchestration import (
    ExecutionOutcome,
    TaskExecutionResult,
    WorkflowEngine,
    WorkflowStatus,
    build_coding_plan,
    create_default_registry,
)


class FakeExecutor:

    def execute(self, request):

        print(
            f"\nAgent: {request.agent.agent_id}"
        )

        print(
            f"Task: {request.task.task_id}"
        )

        print(
            f"Received messages: "
            f"{len(request.messages)}"
        )

        for message in request.messages:

            print(
                f"  Message {message.sequence}: "
                f"{message.sender_agent_id} -> "
                f"{message.recipient_agent_id}"
            )

        return TaskExecutionResult(
            outcome=ExecutionOutcome.COMPLETED,
            output=(
                f"{request.task.task_id} completed"
            ),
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

    print("=== Agent Communication ===")

    result = engine.run(
        graph.plan
    )

    print("\n=== Message History ===")

    for message in result.messages:

        print(
            message.sequence,
            message.message_type.value,
            message.sender_agent_id,
            "->",
            message.recipient_agent_id,
        )

    print("\n=== Workflow Summary ===")

    print(
        "Workflow ID:",
        result.workflow_id,
    )

    print(
        "Status:",
        result.status.value,
    )

    print(
        "Completed tasks:",
        result.completed_count,
    )

    print(
        "Total messages:",
        len(result.messages),
    )

    assert (
        result.status
        is WorkflowStatus.COMPLETED
    )

    assert result.completed_count == 4

    assert len(result.messages) == 3

    print(
        "\nPASS: structured agent communication"
    )


if __name__ == "__main__":
    main()
