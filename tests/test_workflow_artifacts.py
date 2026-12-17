
"""Tests for workflow artifact storage and context selection."""

import hashlib

import pytest

from pydantic import ValidationError

from devagent.orchestration import (
    ArtifactStore,
    ArtifactStoreError,
    ExecutionOutcome,
    MessageBus,
    MessageBusError,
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
    build_task_context,
    create_default_registry,
)


def make_task(
    task_id,
    depends_on=(),
):
    return TaskSpec(
        task_id=task_id,
        agent_id="planner",
        task_type=TaskType.PLAN,
        description="test artifact",
        depends_on=depends_on,
        acceptance_criteria=(
            "produce output",
        ),
    )


def make_graph():

    return TaskGraph(
        WorkflowPlan(
            goal="test artifacts",
            tasks=(
                make_task("a"),
                make_task("b"),
                make_task(
                    "c",
                    depends_on=("a", "b"),
                ),
                make_task(
                    "d",
                    depends_on=("c",),
                ),
            ),
        )
    )


def completed(
    task_id,
    output="artifact content",
):
    return TaskState(
        task_id=task_id,
        status=TaskStatus.COMPLETED,
        attempts=1,
        output=output,
    )


def test_artifact_creation():

    store = ArtifactStore(
        make_graph()
    )

    reference = store.commit(
        completed("a", "hello")
    )

    assert reference.workflow_id == store.workflow_id

    assert reference.producer_task_id == "a"

    assert (
        reference.producer_agent_id
        == "planner"
    )

    assert reference.size_bytes == 5

    assert reference.sha256 == hashlib.sha256(
        b"hello"
    ).hexdigest()

    assert store.total_bytes == 5
    assert len(store) == 1


def test_utf8_byte_count():

    store = ArtifactStore(
        make_graph()
    )

    reference = store.commit(
        completed("a", "你好")
    )

    assert reference.size_bytes == 6
    assert store.total_bytes == 6


def test_direct_dependency_access():

    store = ArtifactStore(
        make_graph()
    )

    reference = store.commit(
        completed("a", "hello")
    )

    assert store.read_for_task(
        reference,
        "c",
    ) == "hello"


@pytest.mark.parametrize(
    "consumer",
    [
        pytest.param(
            "a",
            id="producer_task",
        ),
        pytest.param(
            "b",
            id="independent_task",
        ),
        pytest.param(
            "d",
            id="transitive_dependency",
        ),
    ],
)
def test_unauthorized_artifact_access(consumer):

    store = ArtifactStore(
        make_graph()
    )

    reference = store.commit(
        completed("a")
    )

    with pytest.raises(
        ArtifactStoreError,
        match="direct dependency",
    ):

        store.read_for_task(
            reference,
            consumer,
        )


def test_cross_workflow_access():

    first = ArtifactStore(
        make_graph()
    )

    second = ArtifactStore(
        make_graph()
    )

    reference = first.commit(
        completed("a")
    )

    with pytest.raises(
        ArtifactStoreError,
        match="another workflow",
    ):

        second.read_for_task(
            reference,
            "c",
        )


def test_forged_reference():

    store = ArtifactStore(
        make_graph()
    )

    reference = store.commit(
        completed("a")
    )

    forged = reference.model_copy(
        update={
            "sha256": "0" * 64,
        }
    )

    with pytest.raises(
        ArtifactStoreError,
        match="reference mismatch",
    ):

        store.read_for_task(
            forged,
            "c",
        )


def test_duplicate_artifact():

    store = ArtifactStore(
        make_graph()
    )

    store.commit(
        completed("a")
    )

    with pytest.raises(
        ArtifactStoreError,
        match="already committed",
    ):

        store.commit(
            completed("a")
        )

    assert len(store) == 1


def test_incomplete_task_cannot_commit():

    store = ArtifactStore(
        make_graph()
    )

    with pytest.raises(
        ArtifactStoreError,
        match="only completed",
    ):

        store.commit(
            TaskState(
                task_id="a",
            )
        )

    assert len(store) == 0


def test_missing_dependency_artifact():

    store = ArtifactStore(
        make_graph()
    )

    with pytest.raises(
        ArtifactStoreError,
        match="dependency artifacts",
    ):

        store.commit(
            completed("c")
        )


def test_artifact_store_capacity():

    store = ArtifactStore(
        make_graph(),
        max_total_bytes=5,
    )

    store.commit(
        completed("a", "hello")
    )

    with pytest.raises(
        ArtifactStoreError,
        match="capacity exceeded",
    ):

        store.commit(
            completed("b", "world")
        )

    assert len(store) == 1
    assert store.total_bytes == 5


def test_artifact_integrity_detection():

    store = ArtifactStore(
        make_graph()
    )

    reference = store.commit(
        completed("a", "hello")
    )

    from devagent.orchestration.artifacts import (
        StoredArtifact,
    )

    # synthetic corruption of an internal record
    store._items[
        reference.artifact_id
    ] = StoredArtifact(
        reference=reference,
        content="modified",
    )

    with pytest.raises(
        ArtifactStoreError,
        match="integrity check failed",
    ):

        store.read_for_task(
            reference,
            "c",
        )


def test_context_budget_selection():

    store = ArtifactStore(
        make_graph()
    )

    first = store.commit(
        completed("a", "aaaa")
    )

    second = store.commit(
        completed("b", "bbbbbb")
    )

    context = build_task_context(
        store,
        "c",
        (second, first),
        max_evidence_bytes=5,
    )

    assert context.used_evidence_bytes == 4

    assert len(context.selected) == 1

    assert (
        context.selected[0].reference
        == first
    )

    assert context.omitted == (
        second,
    )


def test_context_zero_budget():

    store = ArtifactStore(
        make_graph()
    )

    first = store.commit(
        completed("a")
    )

    second = store.commit(
        completed("b")
    )

    context = build_task_context(
        store,
        "c",
        (first, second),
        max_evidence_bytes=0,
    )

    assert context.selected == ()
    assert context.used_evidence_bytes == 0

    assert context.omitted == (
        first,
        second,
    )


def test_context_missing_reference():

    store = ArtifactStore(
        make_graph()
    )

    first = store.commit(
        completed("a")
    )

    with pytest.raises(
        ArtifactStoreError,
        match="dependencies do not match",
    ):

        build_task_context(
            store,
            "c",
            (first,),
        )


def test_context_duplicate_reference():

    store = ArtifactStore(
        make_graph()
    )

    first = store.commit(
        completed("a")
    )

    with pytest.raises(
        ArtifactStoreError,
        match="duplicate dependency",
    ):

        build_task_context(
            store,
            "c",
            (first, first),
        )


def test_root_task_context():

    store = ArtifactStore(
        make_graph()
    )

    context = build_task_context(
        store,
        "a",
        (),
    )

    assert context.selected == ()
    assert context.omitted == ()
    assert context.used_evidence_bytes == 0


def test_message_contains_artifact_reference():

    graph = make_graph()

    store = ArtifactStore(
        graph
    )

    bus = MessageBus(
        graph,
        artifact_store=store,
    )

    message = bus.publish_result(
        completed("a", "hello")
    )[0]

    assert message.payload.output is None

    assert (
        message.payload.artifact_ref
        == store.references()[0]
    )

    assert (
        bus.workflow_id
        == store.workflow_id
    )


def test_inline_message_compatibility():

    bus = MessageBus(
        make_graph()
    )

    message = bus.publish_result(
        completed("a", "hello")
    )[0]

    assert message.payload.output == "hello"

    assert message.payload.artifact_ref is None


def test_message_requires_one_payload():

    with pytest.raises(
        ValidationError,
    ):

        TaskResultPayload()


def test_message_rejects_both_payloads():

    store = ArtifactStore(
        make_graph()
    )

    reference = store.commit(
        completed("a")
    )

    with pytest.raises(
        ValidationError,
    ):

        TaskResultPayload(
            output="duplicate content",
            artifact_ref=reference,
        )


def test_artifact_publication_capacity_failure():

    graph = make_graph()

    store = ArtifactStore(
        graph,
        max_total_bytes=0,
    )

    bus = MessageBus(
        graph,
        artifact_store=store,
    )

    with pytest.raises(
        MessageBusError,
        match="artifact publication",
    ):

        bus.publish_result(
            completed("a")
        )

    assert bus.history() == ()
    assert len(store) == 0


class FakeExecutor:

    def __init__(self):

        self.calls = []

    def execute(
        self,
        request,
    ):

        self.calls.append(
            request
        )

        return TaskExecutionResult(
            outcome=ExecutionOutcome.COMPLETED,
            output=f"result-{request.task.task_id}",
        )


def test_workflow_artifact_integration():

    executor = FakeExecutor()

    engine = WorkflowEngine(
        create_default_registry(),
        executor,
    )

    result = engine.run(
        make_graph().plan
    )

    assert result.status is WorkflowStatus.COMPLETED

    assert len(result.artifacts) == 4

    assert len(result.messages) == 3

    assert all(
        message.payload.output is None
        for message in result.messages
    )

    assert all(
        message.payload.artifact_ref is not None
        for message in result.messages
    )

    assert all(
        reference.workflow_id
        == result.workflow_id
        for reference in result.artifacts
    )

    request = next(
        item
        for item in executor.calls
        if item.task.task_id == "c"
    )

    assert request.context is not None

    assert len(
        request.context.selected
    ) == 2

    assert tuple(
        evidence.content
        for evidence in request.context.selected
    ) == (
        "result-a",
        "result-b",
    )


def test_workflow_context_budget():

    executor = FakeExecutor()

    engine = WorkflowEngine(
        create_default_registry(),
        executor,
        max_evidence_bytes=8,
    )

    result = engine.run(
        make_graph().plan
    )

    assert result.status is WorkflowStatus.COMPLETED

    request = next(
        item
        for item in executor.calls
        if item.task.task_id == "c"
    )

    assert request.context.used_evidence_bytes == 8

    assert len(request.context.selected) == 1

    assert len(request.context.omitted) == 1

    # preserve the existing executor interface
    assert len(request.dependencies) == 2


def test_artifacts_are_isolated_between_runs():

    engine = WorkflowEngine(
        create_default_registry(),
        FakeExecutor(),
    )

    first = engine.run(
        make_graph().plan
    )

    second = engine.run(
        make_graph().plan
    )

    assert first.workflow_id != second.workflow_id

    assert {
        ref.artifact_id
        for ref in first.artifacts
    }.isdisjoint(
        ref.artifact_id
        for ref in second.artifacts
    )
