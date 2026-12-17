
"""Workflow-local artifact storage and integrity checks."""

from dataclasses import dataclass
from enum import Enum
import hashlib
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
)

from devagent.orchestration.graph import (
    GraphError,
    TaskGraph,
)

from devagent.orchestration.models import AgentId

from devagent.orchestration.state import (
    MAX_TASK_OUTPUT_CHARS,
    TaskState,
    TaskStatus,
)

from devagent.orchestration.tasks import (
    MAX_TASKS,
    TaskId,
    WorkflowPlan,
)


MAX_ARTIFACT_BYTES = (
    MAX_TASK_OUTPUT_CHARS * 4
)

MAX_STORE_BYTES = (
    MAX_TASKS * MAX_ARTIFACT_BYTES
)


class ArtifactStoreError(ValueError):
    """Invalid artifact operation."""


class ArtifactKind(str, Enum):
    TASK_RESULT = "task_result"


class ArtifactRef(BaseModel):
    """Immutable reference to a stored task result."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    artifact_id: UUID = Field(
        default_factory=uuid4,
    )

    workflow_id: UUID

    kind: ArtifactKind = ArtifactKind.TASK_RESULT

    producer_task_id: TaskId
    producer_agent_id: AgentId

    size_bytes: int = Field(
        strict=True,
        gt=0,
        le=MAX_ARTIFACT_BYTES,
    )

    sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
    )


@dataclass(frozen=True, slots=True)
class StoredArtifact:
    """Internal artifact record."""

    reference: ArtifactRef
    content: str


def _encode(content: str) -> bytes:

    try:
        return content.encode("utf-8")

    except UnicodeError:

        raise ArtifactStoreError(
            "invalid artifact encoding"
        ) from None


class ArtifactStore:
    """In-memory artifact storage for one workflow."""

    def __init__(
        self,
        graph: TaskGraph,
        *,
        max_total_bytes: int = MAX_STORE_BYTES,
    ):

        if not isinstance(graph, TaskGraph):
            raise TypeError(
                "expected TaskGraph"
            )

        if (
            type(max_total_bytes) is not int
            or not (
                0 <= max_total_bytes <= MAX_STORE_BYTES
            )
        ):

            raise ValueError(
                "invalid artifact store capacity"
            )

        self._graph = graph

        self._workflow_id = uuid4()

        self._max_total_bytes = max_total_bytes

        self._total_bytes = 0

        self._items: dict[
            UUID, StoredArtifact
        ] = {}

        self._by_task: dict[
            str, ArtifactRef
        ] = {}

    @property
    def workflow_id(self) -> UUID:
        return self._workflow_id

    @property
    def plan(self) -> WorkflowPlan:
        return self._graph.plan

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def _require_task(
        self,
        task_id,
    ):

        try:
            return self._graph.get(
                task_id
            )

        except GraphError:

            raise ArtifactStoreError(
                "unknown artifact task"
            ) from None

    def dependency_ids(
        self,
        task_id: str,
    ) -> tuple[str, ...]:

        return self._require_task(
            task_id
        ).depends_on

    def commit(
        self,
        state: TaskState,
    ) -> ArtifactRef:
        """Store one completed task result."""

        if not isinstance(state, TaskState):

            raise ArtifactStoreError(
                "expected TaskState"
            )

        try:
            state = TaskState.model_validate(
                state.model_dump()
            )

        except ValidationError:

            raise ArtifactStoreError(
                "invalid task state"
            ) from None

        task = self._require_task(
            state.task_id
        )

        if (
            state.status is not TaskStatus.COMPLETED
            or state.output is None
        ):

            raise ArtifactStoreError(
                "only completed task output "
                "can be committed"
            )

        if task.task_id in self._by_task:

            raise ArtifactStoreError(
                "task artifact already committed"
            )

        if not set(task.depends_on).issubset(
            self._by_task
        ):

            raise ArtifactStoreError(
                "dependency artifacts are missing"
            )

        raw = _encode(
            state.output
        )

        if len(raw) > MAX_ARTIFACT_BYTES:

            raise ArtifactStoreError(
                "artifact exceeds size limit"
            )

        if (
            self._total_bytes + len(raw)
            > self._max_total_bytes
        ):

            raise ArtifactStoreError(
                "artifact store capacity exceeded"
            )

        reference = ArtifactRef(
            workflow_id=self._workflow_id,
            producer_task_id=task.task_id,
            producer_agent_id=task.agent_id,
            size_bytes=len(raw),
            sha256=hashlib.sha256(
                raw
            ).hexdigest(),
        )

        self._items[
            reference.artifact_id
        ] = StoredArtifact(
            reference=reference,
            content=state.output,
        )

        self._by_task[
            task.task_id
        ] = reference

        self._total_bytes += len(raw)

        return reference

    def read_for_task(
        self,
        reference: ArtifactRef,
        consumer_task_id: str,
    ) -> str:
        """Read an artifact from a direct dependency."""

        consumer = self._require_task(
            consumer_task_id
        )

        if not isinstance(
            reference,
            ArtifactRef,
        ):

            raise ArtifactStoreError(
                "invalid artifact reference"
            )

        try:
            reference = ArtifactRef.model_validate(
                reference.model_dump()
            )

        except ValidationError:

            raise ArtifactStoreError(
                "invalid artifact reference"
            ) from None

        if (
            reference.workflow_id
            != self._workflow_id
        ):

            raise ArtifactStoreError(
                "artifact belongs to another workflow"
            )

        if (
            reference.producer_task_id
            not in consumer.depends_on
        ):

            raise ArtifactStoreError(
                "artifact is not a direct dependency"
            )

        record = self._items.get(
            reference.artifact_id
        )

        if record is None:

            raise ArtifactStoreError(
                "artifact not found"
            )

        if record.reference != reference:

            raise ArtifactStoreError(
                "artifact reference mismatch"
            )

        raw = _encode(
            record.content
        )

        if (
            len(raw) != reference.size_bytes
            or hashlib.sha256(raw).hexdigest()
            != reference.sha256
        ):

            raise ArtifactStoreError(
                "artifact integrity check failed"
            )

        return record.content

    def references(
        self,
    ) -> tuple[ArtifactRef, ...]:

        return tuple(
            record.reference
            for record in self._items.values()
        )

    def __len__(self) -> int:

        return len(self._items)
