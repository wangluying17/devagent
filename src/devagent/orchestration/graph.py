
"""Validated directed acyclic task graph."""

from collections.abc import Iterable
import heapq

from devagent.orchestration.tasks import (
    TaskSpec,
    WorkflowPlan,
)


class GraphError(ValueError):
    """Invalid workflow dependency graph."""


class TaskGraph:
    """Dependency graph for a validated workflow plan."""

    def __init__(self, plan: WorkflowPlan):
        if not isinstance(plan, WorkflowPlan):
            raise TypeError("expected WorkflowPlan")

        # validate again at the graph boundary
        self._plan = WorkflowPlan.model_validate(
            plan.model_dump()
        )

        self._tasks: dict[str, TaskSpec] = {}

        for task in self._plan.tasks:
            if task.task_id in self._tasks:
                raise GraphError(
                    f"duplicate task: {task.task_id}"
                )

            self._tasks[task.task_id] = task

        self._validate_dependencies()

        self._order = self._sort_topologically()

    @property
    def plan(self) -> WorkflowPlan:
        return self._plan

    def _validate_dependencies(self) -> None:
        """Reject invalid dependency references."""

        for task in self._tasks.values():

            for dependency in task.depends_on:

                if dependency == task.task_id:
                    raise GraphError(
                        f"self dependency: "
                        f"{task.task_id}"
                    )

                if dependency not in self._tasks:
                    raise GraphError(
                        f"unknown dependency: "
                        f"{dependency}"
                    )

    def _sort_topologically(
        self,
    ) -> tuple[str, ...]:
        """Use Kahn's algorithm with stable ordering."""

        indegree = {
            task_id: len(task.depends_on)
            for task_id, task in self._tasks.items()
        }

        successors = {
            task_id: []
            for task_id in self._tasks
        }

        for task in self._tasks.values():

            for dependency in task.depends_on:

                successors[dependency].append(
                    task.task_id
                )

        ready = [
            task_id
            for task_id, degree in indegree.items()
            if degree == 0
        ]

        heapq.heapify(ready)

        ordered = []

        while ready:

            task_id = heapq.heappop(ready)

            ordered.append(task_id)

            for successor in successors[task_id]:

                indegree[successor] -= 1

                if indegree[successor] == 0:
                    heapq.heappush(
                        ready,
                        successor,
                    )

        if len(ordered) != len(self._tasks):
            raise GraphError(
                "workflow contains a dependency cycle"
            )

        return tuple(ordered)

    def get(self, task_id: str) -> TaskSpec:
        """Return a task by its identifier."""

        try:
            return self._tasks[task_id]
        except KeyError:
            raise GraphError(
                f"unknown task: {task_id}"
            ) from None

    def topological_order(
        self,
    ) -> tuple[str, ...]:
        """Return deterministic dependency order."""

        return self._order

    def ready_tasks(
        self,
        completed: Iterable[str] = (),
    ) -> tuple[str, ...]:
        """Return incomplete tasks with satisfied dependencies."""

        if isinstance(completed, (str, bytes)):
            raise GraphError(
                "completed tasks must be a collection"
            )

        values = tuple(completed)

        if any(
            not isinstance(value, str)
            for value in values
        ):
            raise GraphError(
                "invalid completed task identifier"
            )

        completed_ids = frozenset(values)

        if not completed_ids.issubset(self._tasks):
            raise GraphError(
                "unknown completed task"
            )

        # reject inconsistent completion sets
        for task_id in completed_ids:

            task = self._tasks[task_id]

            if not set(task.depends_on).issubset(
                completed_ids
            ):
                raise GraphError(
                    "completed task has incomplete "
                    "dependencies"
                )

        return tuple(
            task_id
            for task_id in self._order
            if task_id not in completed_ids
            and set(
                self._tasks[task_id].depends_on
            ).issubset(completed_ids)
        )

    def __len__(self) -> int:
        return len(self._tasks)
