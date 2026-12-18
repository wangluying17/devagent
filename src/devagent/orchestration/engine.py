
"""Deterministic sequential workflow execution engine."""

from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from devagent.orchestration.artifacts import (
    ArtifactRef,
    ArtifactStore,
    ArtifactStoreError,
)

from devagent.orchestration.task_context import (
    DEFAULT_EVIDENCE_BYTES,
    TaskContext,
    build_task_context,
    validate_evidence_budget,
)

from devagent.orchestration.messages import (
    AgentMessage,
    MessageBus,
    MessageBusError,
)

from devagent.orchestration.models import AgentSpec

from devagent.orchestration.planner import (
    validate_plan,
)

from devagent.orchestration.registry import (
    AgentRegistry,
)

from devagent.orchestration.state import (
    ExecutionOutcome,
    TaskDiagnostic,
    TaskExecutionResult,
    TaskState,
    TaskStatus,
    WorkflowStatus,
    transition_task,
)

from devagent.orchestration.tasks import (
    TaskSpec,
    WorkflowPlan,
)


@dataclass(frozen=True, slots=True)
class DependencyOutput:
    """Committed output of a direct dependency."""

    task_id: str
    output: str


@dataclass(frozen=True, slots=True)
class TaskRequest:
    """Input supplied to a trusted task executor."""

    goal: str
    task: TaskSpec
    agent: AgentSpec

    dependencies: tuple[
        DependencyOutput, ...
    ] = ()

    workflow_id: UUID | None = None

    messages: tuple[
        AgentMessage, ...
    ] = ()
    context: TaskContext | None = None


class TaskExecutor(Protocol):
    """Abstract task execution interface."""

    def execute(
        self,
        request: TaskRequest,
    ) -> TaskExecutionResult:
        ...


@dataclass(frozen=True, slots=True)
class TaskTransition:
    """In-memory task state transition record."""

    task_id: str
    previous: TaskStatus
    current: TaskStatus
    attempts: int


@dataclass(frozen=True, slots=True)
class WorkflowResult:
    """Result or suspension snapshot of a workflow."""

    status: WorkflowStatus

    tasks: tuple[TaskState, ...]

    dispatch_order: tuple[str, ...]

    transitions: tuple[TaskTransition, ...]

    workflow_id: UUID | None = None

    messages: tuple[AgentMessage, ...] = ()

    diagnostic: str | None = None
    artifacts: tuple[ArtifactRef, ...] = ()

    def get_task(
        self,
        task_id: str,
    ) -> TaskState:

        for task in self.tasks:

            if task.task_id == task_id:
                return task

        raise KeyError(task_id)

    @property
    def completed_count(self) -> int:

        return sum(
            task.status is TaskStatus.COMPLETED
            for task in self.tasks
        )

    @property
    def failed_count(self) -> int:

        return sum(
            task.status is TaskStatus.FAILED
            for task in self.tasks
        )

    @property
    def blocked_count(self) -> int:

        return sum(
            task.status is TaskStatus.BLOCKED
            for task in self.tasks
        )


class WorkflowEngine:
    """Execute a validated DAG sequentially."""


    def __init__(
        self,
        registry: AgentRegistry,
        executor: TaskExecutor,
        *,
        max_evidence_bytes: int = (
            DEFAULT_EVIDENCE_BYTES
        ),
    ):

        validate_evidence_budget(
            max_evidence_bytes
        )

        self.registry = registry
        self.executor = executor

        self.max_evidence_bytes = (
            max_evidence_bytes
        )

    def run(
        self,
        plan: WorkflowPlan,
    ) -> WorkflowResult:
        """Run a new isolated workflow."""

        graph = validate_plan(
            plan,
            self.registry,
        )

        order = graph.topological_order()

        store = ArtifactStore(graph)

        bus = MessageBus(
            graph,
            artifact_store=store,
        )

        states = {
            task_id: TaskState(
                task_id=task_id,
            )
            for task_id in order
        }

        agents = {
            task.task_id: self.registry.get(
                task.agent_id
            )
            for task in graph.plan.tasks
        }

        dispatch_order = []
        transitions = []

        def change(
            task_id,
            target,
            **updates,
        ):
            previous = states[task_id]

            current = transition_task(
                previous,
                target,
                **updates,
            )

            states[task_id] = current

            transitions.append(
                TaskTransition(
                    task_id=task_id,
                    previous=previous.status,
                    current=current.status,
                    attempts=current.attempts,
                )
            )

        def snapshot(
            status,
            diagnostic=None,
        ):
            return WorkflowResult(
                status=status,
                tasks=tuple(
                    states[task_id]
                    for task_id in order
                ),
                dispatch_order=tuple(
                    dispatch_order
                ),
                transitions=tuple(
                    transitions
                ),
                workflow_id=bus.workflow_id,
                messages=bus.history(),
                diagnostic=diagnostic,
                artifacts=store.references(),
            )

        for task_id in order:

            task = graph.get(task_id)

            dependencies = tuple(
                states[dependency]
                for dependency in task.depends_on
            )

            if any(
                dep.status in {
                    TaskStatus.FAILED,
                    TaskStatus.BLOCKED,
                    TaskStatus.CANCELLED,
                }
                for dep in dependencies
            ):

                change(
                    task_id,
                    TaskStatus.BLOCKED,
                    diagnostic=(
                        TaskDiagnostic.DEPENDENCY_FAILED
                    ),
                )

                continue

            if any(
                dep.status
                is not TaskStatus.COMPLETED
                for dep in dependencies
            ):
                raise RuntimeError(
                    "workflow dependency invariant violated"
                )

            # obtain committed dependency messages
            messages = bus.inbox(task_id)

            by_source = {
                message.source_task_id: message
                for message in messages
            }

            if (
                len(by_source) != len(messages)
                or set(by_source)
                != set(task.depends_on)
            ):

                return snapshot(
                    WorkflowStatus.INTERRUPTED,
                    "dependency_message_mismatch",
                )


            dependency_outputs = []
            references = []

            try:

                for dep in dependencies:

                    message = by_source[
                        dep.task_id
                    ]

                    reference = (
                        message.payload.artifact_ref
                    )

                    if (
                        message.workflow_id
                        != bus.workflow_id
                        or message.target_task_id
                        != task_id
                        or message.recipient_agent_id
                        != task.agent_id
                        or reference is None
                        or message.payload.output
                        is not None
                    ):

                        raise ArtifactStoreError(
                            "invalid dependency message"
                        )

                    content = store.read_for_task(
                        reference,
                        task_id,
                    )

                    if content != dep.output:

                        raise ArtifactStoreError(
                            "dependency artifact mismatch"
                        )

                    references.append(
                        reference
                    )

                    # preserve the existing executor interface
                    dependency_outputs.append(
                        DependencyOutput(
                            task_id=dep.task_id,
                            output=content,
                        )
                    )

                context = build_task_context(
                    store,
                    task_id,
                    tuple(references),
                    max_evidence_bytes=(
                        self.max_evidence_bytes
                    ),
                )

            except ArtifactStoreError:

                return snapshot(
                    WorkflowStatus.INTERRUPTED,
                    "dependency_artifact_mismatch",
                )

            request = TaskRequest(
                goal=graph.plan.goal,
                task=task,
                agent=agents[task_id],
                dependencies=tuple(
                    dependency_outputs
                ),
                workflow_id=bus.workflow_id,
                messages=messages,
                context=context,
            )


            change(
                task_id,
                TaskStatus.READY,
            )

            change(
                task_id,
                TaskStatus.RUNNING,
            )

            dispatch_order.append(task_id)

            status, output, diagnostic = (
                self._invoke(request)
            )

            change(
                task_id,
                status,
                output=output,
                diagnostic=diagnostic,
            )

            if status is TaskStatus.COMPLETED:

                try:
                    bus.publish_result(
                        states[task_id]
                    )

                except MessageBusError:

                    return snapshot(
                        WorkflowStatus.INTERRUPTED,
                        "message_publication_failed",
                    )

            if status is TaskStatus.WAITING_APPROVAL:

                return snapshot(
                    WorkflowStatus.WAITING_APPROVAL
                )

            if status is TaskStatus.INTERRUPTED:

                return snapshot(
                    WorkflowStatus.INTERRUPTED
                )

        if all(
            state.status is TaskStatus.COMPLETED
            for state in states.values()
        ):

            return snapshot(
                WorkflowStatus.COMPLETED
            )

        return snapshot(
            WorkflowStatus.FAILED
        )

    def _invoke(
        self,
        request: TaskRequest,
    ) -> tuple[
        TaskStatus,
        str | None,
        TaskDiagnostic | None,
    ]:
        """Invoke the executor and normalize its result."""

        try:
            result = self.executor.execute(
                request
            )

        except KeyboardInterrupt:

            return (
                TaskStatus.INTERRUPTED,
                None,
                TaskDiagnostic.EXECUTOR_INTERRUPTED,
            )

        except Exception:

            return (
                TaskStatus.INTERRUPTED,
                None,
                TaskDiagnostic.EXECUTOR_EXCEPTION,
            )

        if not isinstance(
            result,
            TaskExecutionResult,
        ):

            return (
                TaskStatus.INTERRUPTED,
                None,
                TaskDiagnostic.INVALID_EXECUTOR_RESULT,
            )

        try:
            result = TaskExecutionResult.model_validate(
                result.model_dump()
            )

        except Exception:

            return (
                TaskStatus.INTERRUPTED,
                None,
                TaskDiagnostic.INVALID_EXECUTOR_RESULT,
            )

        if result.outcome is ExecutionOutcome.COMPLETED:

            return (
                TaskStatus.COMPLETED,
                result.output,
                None,
            )

        if result.outcome is ExecutionOutcome.FAILED:

            return (
                TaskStatus.FAILED,
                None,
                TaskDiagnostic.REPORTED_FAILURE,
            )

        if (
            result.outcome
            is ExecutionOutcome.WAITING_APPROVAL
        ):

            return (
                TaskStatus.WAITING_APPROVAL,
                None,
                TaskDiagnostic.APPROVAL_REQUIRED,
            )

        return (
            TaskStatus.INTERRUPTED,
            None,
            TaskDiagnostic.EXECUTOR_INTERRUPTED,
        )
