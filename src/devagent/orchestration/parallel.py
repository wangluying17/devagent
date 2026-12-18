"""Bounded parallel scheduling for trusted read-only tasks."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from uuid import UUID

from devagent.orchestration.artifacts import (
    ArtifactRef,
    ArtifactStore,
)
from devagent.orchestration.budget import (
    ModelCallBudget,
    ModelCallBudgetExceeded,
)
from devagent.orchestration.engine import (
    DependencyOutput,
    TaskRequest,
)
from devagent.orchestration.messages import (
    AgentMessage,
    MessageBus,
)
from devagent.orchestration.models import TaskType
from devagent.orchestration.planner import validate_plan
from devagent.orchestration.state import (
    ExecutionOutcome,
    TaskDiagnostic,
    TaskExecutionResult,
    TaskState,
    TaskStatus,
    WorkflowStatus,
    transition_task,
)
from devagent.orchestration.task_context import (
    build_task_context,
)


@dataclass(frozen=True)
class ParallelWorkflowResult:

    workflow_id: UUID
    status: WorkflowStatus
    tasks: tuple[TaskState, ...]
    dispatch_order: tuple[str, ...]
    messages: tuple[AgentMessage, ...]
    artifacts: tuple[ArtifactRef, ...]
    budget: dict[str, int]
    diagnostic: str | None = None

    def get_task(self, task_id: str) -> TaskState:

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


class ParallelWorkflowEngine:
    """Execute independent read-only tasks in bounded batches."""

    def __init__(
        self,
        registry,
        executor_factory,
        *,
        max_workers: int = 2,
        max_model_calls: int = 16,
        max_evidence_bytes: int = 16384,
        read_only: bool = False,
    ):

        if (
            type(max_workers) is not int
            or not 1 <= max_workers <= 8
        ):
            raise ValueError(
                "max_workers must be between 1 and 8"
            )

        if (
            type(max_evidence_bytes) is not int
            or not 1 <= max_evidence_bytes <= 65536
        ):
            raise ValueError(
                "invalid evidence budget"
            )

        if read_only is not True:
            raise ValueError(
                "trusted read-only execution must be explicit"
            )

        if not callable(executor_factory):
            raise TypeError(
                "executor_factory must be callable"
            )

        self.registry = registry
        self.executor_factory = executor_factory
        self.max_workers = max_workers
        self.max_evidence_bytes = max_evidence_bytes

        self.budget = ModelCallBudget(
            max_model_calls
        )

        self._used = False

    def _execute(self, request):

        try:

            # create isolated executor resources inside the worker
            executor = self.executor_factory(
                self.budget
            )

            result = executor.execute(request)

            if not isinstance(
                result, TaskExecutionResult
            ):
                return (
                    None,
                    "invalid_executor_result",
                )

            # validate again before the coordinator consumes it
            result = TaskExecutionResult.model_validate(
                result.model_dump()
            )

            return result, None

        except ModelCallBudgetExceeded:
            return None, "model_call_budget_exhausted"

        except (Exception, KeyboardInterrupt, SystemExit):
            return None, "executor_exception"

    def _request(
        self,
        plan,
        task,
        store,
        bus,
    ):

        messages = tuple(
            bus.inbox(task.task_id)
        )

        references = tuple(
            message.payload.artifact_ref
            for message in messages
        )

        if any(
            reference is None
            for reference in references
        ):
            raise RuntimeError(
                "artifact reference required"
            )

        context = build_task_context(
            store,
            task.task_id,
            references,
            max_evidence_bytes=(
                self.max_evidence_bytes
            ),
        )

        if context.omitted:
            raise RuntimeError(
                "required dependency evidence unavailable"
            )

        dependencies = tuple(
            DependencyOutput(
                task_id=(
                    evidence.reference.producer_task_id
                ),
                output=evidence.content,
            )
            for evidence in context.selected
        )

        return TaskRequest(
            goal=plan.goal,
            task=task,
            agent=self.registry.get(
                task.agent_id
            ),
            dependencies=dependencies,
            workflow_id=store.workflow_id,
            messages=messages,
            context=context,
        )

    def _validate_read_only(self, plan):

        permitted_tools = {
            "read_file",
            "list_files",
            "mcp__filesystem__read_file",
            "mcp__filesystem__list_files",
        }

        for task in plan.tasks:

            if task.task_type not in {
                TaskType.PLAN,
                TaskType.REVIEW,
            }:
                raise ValueError(
                    "parallel execution supports "
                    "planning and review tasks only"
                )

            agent = self.registry.get(
                task.agent_id
            )

            if not set(
                agent.allowed_tools
            ) <= permitted_tools:
                raise ValueError(
                    "agent has unsupported parallel tools"
                )

    def run(self, plan) -> ParallelWorkflowResult:

        if self._used:
            raise RuntimeError(
                "parallel engine cannot be reused"
            )

        graph = validate_plan(
            plan,
            self.registry,
        )

        self._validate_read_only(plan)

        self._used = True

        store = ArtifactStore(graph)

        bus = MessageBus(
            graph,
            artifact_store=store,
        )

        specs = {
            task.task_id: task
            for task in plan.tasks
        }

        ordered_ids = tuple(sorted(specs))

        states = {
            task_id: TaskState(
                task_id=task_id,
            )
            for task_id in ordered_ids
        }

        dispatch_order = []

        diagnostic = None
        waiting_approval = False
        interrupted = False

        with ThreadPoolExecutor(
            max_workers=self.max_workers
        ) as pool:

            while True:

                # propagate dependency failures before scheduling
                changed = True

                while changed:

                    changed = False

                    for task_id in ordered_ids:

                        if (
                            states[task_id].status
                            is not TaskStatus.PENDING
                        ):
                            continue

                        dependencies = specs[
                            task_id
                        ].depends_on

                        if any(
                            states[dependency].status in {
                                TaskStatus.FAILED,
                                TaskStatus.BLOCKED,
                                TaskStatus.CANCELLED,
                            }
                            for dependency in dependencies
                        ):
                            states[task_id] = transition_task(
                                states[task_id],
                                TaskStatus.BLOCKED,
                                diagnostic=(
                                    TaskDiagnostic.DEPENDENCY_FAILED
                                ),
                            )

                            changed = True

                pending = [
                    task_id
                    for task_id in ordered_ids
                    if states[task_id].status
                    is TaskStatus.PENDING
                ]

                if not pending:
                    break

                if self.budget.remaining == 0:

                    diagnostic = (
                        "model_call_budget_exhausted"
                    )
                    interrupted = True

                    break

                ready = [
                    task_id
                    for task_id in pending
                    if all(
                        states[dependency].status
                        is TaskStatus.COMPLETED
                        for dependency in specs[
                            task_id
                        ].depends_on
                    )
                ]

                if not ready:

                    diagnostic = (
                        "no_schedulable_tasks"
                    )
                    interrupted = True

                    break

                batch = ready[:self.max_workers]

                # prepare all requests on the coordinator thread
                try:

                    requests = {
                        task_id: self._request(
                            plan,
                            specs[task_id],
                            store,
                            bus,
                        )
                        for task_id in batch
                    }

                except Exception:

                    diagnostic = (
                        "dependency_context_unavailable"
                    )
                    interrupted = True

                    break

                futures = {}

                for task_id in batch:

                    states[task_id] = transition_task(
                        states[task_id],
                        TaskStatus.READY,
                    )

                    states[task_id] = transition_task(
                        states[task_id],
                        TaskStatus.RUNNING,
                    )

                    dispatch_order.append(task_id)

                    futures[task_id] = pool.submit(
                        self._execute,
                        requests[task_id],
                    )

                # finish every submitted task before starting another batch
                for task_id in batch:

                    result, error = (
                        futures[task_id].result()
                    )

                    current = states[task_id]

                    if error is not None:

                        reason = (
                            TaskDiagnostic.INVALID_EXECUTOR_RESULT
                            if error == "invalid_executor_result"
                            else TaskDiagnostic.EXECUTOR_EXCEPTION
                        )

                        states[task_id] = transition_task(
                            current,
                            TaskStatus.INTERRUPTED,
                            diagnostic=reason,
                        )

                        diagnostic = diagnostic or error
                        interrupted = True

                        continue

                    if (
                        result.outcome
                        is ExecutionOutcome.COMPLETED
                    ):

                        states[task_id] = transition_task(
                            current,
                            TaskStatus.COMPLETED,
                            output=result.output,
                        )

                        # shared messages and artifacts are coordinator-owned
                        try:

                            bus.publish_result(
                                states[task_id]
                            )

                        except Exception:

                            diagnostic = (
                                "message_publication_failed"
                            )
                            interrupted = True

                    elif (
                        result.outcome
                        is ExecutionOutcome.FAILED
                    ):

                        states[task_id] = transition_task(
                            current,
                            TaskStatus.FAILED,
                            diagnostic=(
                                TaskDiagnostic.REPORTED_FAILURE
                            ),
                        )

                    elif (
                        result.outcome
                        is ExecutionOutcome.WAITING_APPROVAL
                    ):

                        states[task_id] = transition_task(
                            current,
                            TaskStatus.WAITING_APPROVAL,
                            diagnostic=(
                                TaskDiagnostic.APPROVAL_REQUIRED
                            ),
                        )

                        waiting_approval = True

                    else:

                        states[task_id] = transition_task(
                            current,
                            TaskStatus.INTERRUPTED,
                            diagnostic=(
                                TaskDiagnostic.EXECUTOR_INTERRUPTED
                            ),
                        )

                        interrupted = True

                if interrupted or waiting_approval:
                    break

        # no submitted task remains active here
        if interrupted or waiting_approval:

            for task_id in ordered_ids:

                if states[task_id].status in {
                    TaskStatus.PENDING,
                    TaskStatus.READY,
                }:

                    states[task_id] = transition_task(
                        states[task_id],
                        TaskStatus.CANCELLED,
                        diagnostic=TaskDiagnostic.CANCELLED,
                    )

        if interrupted:

            status = WorkflowStatus.INTERRUPTED

        elif waiting_approval:

            status = WorkflowStatus.WAITING_APPROVAL

        elif all(
            state.status is TaskStatus.COMPLETED
            for state in states.values()
        ):

            status = WorkflowStatus.COMPLETED

        else:

            status = WorkflowStatus.FAILED

        return ParallelWorkflowResult(
            workflow_id=store.workflow_id,
            status=status,
            tasks=tuple(
                states[task_id]
                for task_id in ordered_ids
            ),
            dispatch_order=tuple(dispatch_order),
            messages=tuple(bus.history()),
            artifacts=tuple(store.references()),
            budget=self.budget.summary(),
            diagnostic=diagnostic,
        )