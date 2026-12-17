
"""Deterministic sequential workflow execution engine."""

from dataclasses import dataclass
from typing import Protocol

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
    ):
        self.registry = registry
        self.executor = executor

    def run(
        self,
        plan: WorkflowPlan,
    ) -> WorkflowResult:
        """Run a new workflow without automatic retries."""

        graph = validate_plan(
            plan,
            self.registry,
        )

        order = graph.topological_order()

        states = {
            task_id: TaskState(
                task_id=task_id,
            )
            for task_id in order
        }

        # resolve agent specifications before dispatch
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

        def snapshot(status):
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
            )

        for task_id in order:

            task = graph.get(task_id)

            dependencies = tuple(
                states[dependency]
                for dependency in task.depends_on
            )

            # do not dispatch a task with failed prerequisites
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

            dependency_outputs = []

            for dep in dependencies:

                if dep.output is None:
                    raise RuntimeError(
                        "completed dependency has no output"
                    )

                dependency_outputs.append(
                    DependencyOutput(
                        task_id=dep.task_id,
                        output=dep.output,
                    )
                )

            request = TaskRequest(
                goal=graph.plan.goal,
                task=task,
                agent=agents[task_id],
                dependencies=tuple(
                    dependency_outputs
                ),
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

            # suspension must stop further dispatch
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

            # an exception does not establish whether
            # an external operation has completed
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
