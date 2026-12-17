
"""Offline artifact communication smoke test."""

from devagent.orchestration import (
    ExecutionOutcome,
    TaskExecutionResult,
    WorkflowEngine,
    WorkflowStatus,
    build_coding_plan,
    create_default_registry,
)


class FakeExecutor:

    def execute(
        self,
        request,
    ):

        context = request.context

        print(
            f"\nTask: {request.task.task_id}"
        )

        print(
            f"Agent: {request.agent.agent_id}"
        )

        print(
            "Selected artifacts:",
            len(context.selected),
        )

        print(
            "Omitted artifacts:",
            len(context.omitted),
        )

        print(
            "Evidence bytes:",
            context.used_evidence_bytes,
        )

        return TaskExecutionResult(
            outcome=ExecutionOutcome.COMPLETED,
            output=(
                "synthetic output from "
                f"{request.agent.agent_id}"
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
        max_evidence_bytes=1024,
    )

    print("=== Shared Artifact Workflow ===")

    result = engine.run(
        graph.plan
    )

    print("\n=== Artifact Summary ===")

    for reference in result.artifacts:

        print(
            reference.producer_task_id,
            reference.size_bytes,
            reference.sha256[:12],
        )

    print("\n=== Message References ===")

    for message in result.messages:

        reference = message.payload.artifact_ref

        assert reference is not None

        assert message.payload.output is None

        print(
            message.source_task_id,
            "->",
            message.target_task_id,
            str(reference.artifact_id),
        )

    print("\n=== Workflow Summary ===")

    print(
        "Status:",
        result.status.value,
    )

    print(
        "Artifacts:",
        len(result.artifacts),
    )

    print(
        "Messages:",
        len(result.messages),
    )

    assert (
        result.status
        is WorkflowStatus.COMPLETED
    )

    assert len(result.artifacts) == 4

    assert len(result.messages) == 3

    print(
        "\nPASS: shared workflow artifacts"
    )


if __name__ == "__main__":
    main()
