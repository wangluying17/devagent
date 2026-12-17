
"""Tests for structured agent communication."""

from datetime import timedelta

import pytest

from pydantic import ValidationError

from devagent.orchestration import (
    AgentMessage,
    ExecutionOutcome,
    MessageBus,
    MessageBusError,
    MessageType,
    TaskDiagnostic,
    TaskExecutionResult,
    TaskGraph,
    TaskResultPayload,
    TaskSpec,
    TaskState,
    TaskStatus,
    TaskType,
    WorkflowEngine,
    WorkflowPlan,
    WorkflowStatus,
    create_default_registry,
)


def make_task(
    task_id,
    depends_on=(),
    agent_id="planner",
    task_type=TaskType.PLAN,
):
    return TaskSpec(
        task_id=task_id,
        agent_id=agent_id,
        task_type=task_type,
        description="test task",
        depends_on=depends_on,
        acceptance_criteria=(
            "complete task",
        ),
    )


def make_plan(*tasks):

    return WorkflowPlan(
        goal="test communication",
        tasks=tasks,
    )


def completed_state(
    task_id,
    output="committed result",
):
    return TaskState(
        task_id=task_id,
        status=TaskStatus.COMPLETED,
        attempts=1,
        output=output,
    )


def make_graph():

    return TaskGraph(
        make_plan(
            make_task("a"),
            make_task(
                "b",
                depends_on=("a",),
                agent_id="coder",
                task_type=TaskType.CODE,
            ),
            make_task(
                "c",
                depends_on=("a",),
                agent_id="reviewer",
                task_type=TaskType.REVIEW,
            ),
            make_task(
                "d",
                depends_on=("b", "c"),
                agent_id="tester",
                task_type=TaskType.TEST,
            ),
        )
    )


def test_message_publication():

    bus = MessageBus(
        make_graph()
    )

    messages = bus.publish_result(
        completed_state(
            "a",
            "plan ready",
        )
    )

    assert len(messages) == 2

    first = messages[0]

    assert first.sequence == 1

    assert (
        first.message_type
        is MessageType.TASK_RESULT
    )

    assert first.sender_agent_id == "planner"
    assert first.recipient_agent_id == "coder"
    assert first.source_task_id == "a"
    assert first.target_task_id == "b"
    assert first.payload.output == "plan ready"

    assert first.workflow_id == bus.workflow_id

    assert (
        first.created_at.utcoffset()
        == timedelta(0)
    )


def test_message_json_roundtrip():

    bus = MessageBus(
        make_graph()
    )

    original = bus.publish_result(
        completed_state("a")
    )[0]

    restored = AgentMessage.model_validate_json(
        original.model_dump_json()
    )

    assert restored == original


def test_message_immutable():

    bus = MessageBus(
        make_graph()
    )

    message = bus.publish_result(
        completed_state("a")
    )[0]

    with pytest.raises(ValidationError):
        message.sequence = 100


def test_message_payload_immutable():

    payload = TaskResultPayload(
        output="original"
    )

    with pytest.raises(ValidationError):

        payload.output = "replacement"


def test_empty_payload_rejected():

    with pytest.raises(ValidationError):

        TaskResultPayload(
            output="   "
        )


def test_only_direct_successors_receive_messages():

    bus = MessageBus(
        make_graph()
    )

    bus.publish_result(
        completed_state("a")
    )

    assert len(bus.inbox("b")) == 1
    assert len(bus.inbox("c")) == 1

    assert bus.inbox("a") == ()
    assert bus.inbox("d") == ()


def test_multiple_dependencies():

    bus = MessageBus(
        make_graph()
    )

    bus.publish_result(
        completed_state("a")
    )

    bus.publish_result(
        completed_state("b")
    )

    bus.publish_result(
        completed_state("c")
    )

    inbox = bus.inbox("d")

    assert tuple(
        message.source_task_id
        for message in inbox
    ) == (
        "b",
        "c",
    )

    assert tuple(
        message.sequence
        for message in bus.history()
    ) == (
        1,
        2,
        3,
        4,
    )


def test_leaf_has_no_outgoing_messages():

    bus = MessageBus(
        make_graph()
    )

    for task_id in (
        "a",
        "b",
        "c",
    ):
        bus.publish_result(
            completed_state(task_id)
        )

    assert bus.publish_result(
        completed_state("d")
    ) == ()

    assert len(bus) == 4

    with pytest.raises(
        MessageBusError,
        match="already published",
    ):

        bus.publish_result(
            completed_state("d")
        )


def test_duplicate_publication():

    bus = MessageBus(
        make_graph()
    )

    bus.publish_result(
        completed_state("a")
    )

    with pytest.raises(
        MessageBusError,
        match="already published",
    ):

        bus.publish_result(
            completed_state("a")
        )

    assert len(bus) == 2


def test_missing_dependency_result():

    bus = MessageBus(
        make_graph()
    )

    with pytest.raises(
        MessageBusError,
        match="dependency results",
    ):

        bus.publish_result(
            completed_state("b")
        )

    assert len(bus) == 0


def test_unknown_message_source():

    bus = MessageBus(
        make_graph()
    )

    with pytest.raises(
        MessageBusError,
        match="unknown message task",
    ):

        bus.publish_result(
            completed_state("missing")
        )


def test_unknown_inbox():

    bus = MessageBus(
        make_graph()
    )

    with pytest.raises(MessageBusError):

        bus.inbox("missing")


@pytest.mark.parametrize(
    "state",
    [
        pytest.param(
            TaskState(task_id="a"),
            id="pending",
        ),
        pytest.param(
            TaskState(
                task_id="a",
                status=TaskStatus.RUNNING,
                attempts=1,
            ),
            id="running",
        ),
        pytest.param(
            TaskState(
                task_id="a",
                status=TaskStatus.FAILED,
                attempts=1,
                diagnostic=(
                    TaskDiagnostic.REPORTED_FAILURE
                ),
            ),
            id="failed",
        ),
        pytest.param(
            TaskState(
                task_id="a",
                status=TaskStatus.WAITING_APPROVAL,
                attempts=1,
                diagnostic=(
                    TaskDiagnostic.APPROVAL_REQUIRED
                ),
            ),
            id="waiting_approval",
        ),
    ],
)
def test_incomplete_task_cannot_publish(state):

    bus = MessageBus(
        make_graph()
    )

    with pytest.raises(MessageBusError):

        bus.publish_result(state)

    assert len(bus) == 0


def test_invalid_state_revalidated():

    bus = MessageBus(
        make_graph()
    )

    invalid = completed_state("a").model_copy(
        update={"output": None}
    )

    with pytest.raises(MessageBusError):

        bus.publish_result(invalid)

    assert bus.history() == ()


def test_message_capacity_checked_before_execution():

    with pytest.raises(
        MessageBusError,
        match="message capacity",
    ):

        MessageBus(
            make_graph(),
            max_messages=3,
        )


def test_exact_message_capacity():

    bus = MessageBus(
        make_graph(),
        max_messages=4,
    )

    for task_id in (
        "a",
        "b",
        "c",
        "d",
    ):
        bus.publish_result(
            completed_state(task_id)
        )

    assert len(bus) == 4


def test_workflow_message_isolation():

    first = MessageBus(
        make_graph()
    )

    second = MessageBus(
        make_graph()
    )

    first.publish_result(
        completed_state("a")
    )

    assert first.workflow_id != second.workflow_id
    assert len(first) == 2
    assert len(second) == 0


def test_same_agent_different_tasks():

    graph = TaskGraph(
        make_plan(
            make_task("a"),
            make_task(
                "b",
                depends_on=("a",),
            ),
        )
    )

    bus = MessageBus(graph)

    message = bus.publish_result(
        completed_state("a")
    )[0]

    assert (
        message.sender_agent_id
        == message.recipient_agent_id
    )

    assert (
        message.source_task_id
        != message.target_task_id
    )


class FakeExecutor:

    def __init__(
        self,
        outcomes=None,
    ):
        self.calls = []
        self.outcomes = outcomes or {}

    def execute(self, request):

        self.calls.append(request)

        outcome = self.outcomes.get(
            request.task.task_id,
            ExecutionOutcome.COMPLETED,
        )

        if outcome is ExecutionOutcome.COMPLETED:

            return TaskExecutionResult(
                outcome=outcome,
                output=(
                    f"{request.task.task_id} completed"
                ),
            )

        return TaskExecutionResult(
            outcome=outcome,
        )


def test_engine_message_integration():

    registry = create_default_registry()

    executor = FakeExecutor()

    engine = WorkflowEngine(
        registry,
        executor,
    )

    result = engine.run(
        make_graph().plan
    )

    assert result.status is WorkflowStatus.COMPLETED
    assert result.workflow_id is not None

    assert len(result.messages) == 4

    assert executor.calls[0].messages == ()

    final_request = executor.calls[-1]

    assert final_request.task.task_id == "d"

    assert (
        final_request.workflow_id
        == result.workflow_id
    )

    assert tuple(
        message.source_task_id
        for message in final_request.messages
    ) == (
        "b",
        "c",
    )

    assert tuple(
        dependency.output
        for dependency in final_request.dependencies
    ) == (
        "b completed",
        "c completed",
    )


def test_failed_task_does_not_publish():

    executor = FakeExecutor(
        {
            "a": ExecutionOutcome.FAILED,
        }
    )

    engine = WorkflowEngine(
        create_default_registry(),
        executor,
    )

    result = engine.run(
        make_graph().plan
    )

    assert result.status is WorkflowStatus.FAILED

    assert result.messages == ()

    assert result.dispatch_order == ("a",)


def test_waiting_approval_preserves_previous_messages():

    executor = FakeExecutor(
        {
            "b": ExecutionOutcome.WAITING_APPROVAL,
        }
    )

    engine = WorkflowEngine(
        create_default_registry(),
        executor,
    )

    result = engine.run(
        make_graph().plan
    )

    assert (
        result.status
        is WorkflowStatus.WAITING_APPROVAL
    )

    assert result.dispatch_order == (
        "a",
        "b",
    )

    assert len(result.messages) == 2

    assert all(
        message.source_task_id == "a"
        for message in result.messages
    )


def test_engine_runs_are_isolated():

    executor = FakeExecutor()

    engine = WorkflowEngine(
        create_default_registry(),
        executor,
    )

    first = engine.run(
        make_graph().plan
    )

    second = engine.run(
        make_graph().plan
    )

    assert first.workflow_id != second.workflow_id

    assert len(first.messages) == 4
    assert len(second.messages) == 4

    assert second.messages[0].sequence == 1

    assert {
        message.workflow_id
        for message in second.messages
    } == {
        second.workflow_id,
    }


def test_publication_failure_stops_workflow(
    monkeypatch,
):

    def fail_publication(self, state):
        raise MessageBusError(
            "synthetic publication error"
        )

    monkeypatch.setattr(
        MessageBus,
        "publish_result",
        fail_publication,
    )

    executor = FakeExecutor()

    engine = WorkflowEngine(
        create_default_registry(),
        executor,
    )

    result = engine.run(
        make_graph().plan
    )

    assert result.status is WorkflowStatus.INTERRUPTED

    assert (
        result.diagnostic
        == "message_publication_failed"
    )

    assert result.dispatch_order == ("a",)

    assert (
        result.get_task("a").status
        is TaskStatus.COMPLETED
    )

    assert (
        result.get_task("b").status
        is TaskStatus.PENDING
    )
