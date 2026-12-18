
"""Structured workflow-local agent communication."""

from datetime import datetime, timezone
from enum import Enum
from uuid import UUID, uuid4
from devagent.orchestration.artifacts import (
    ArtifactRef,
    ArtifactStore,
    ArtifactStoreError,
)
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from devagent.orchestration.graph import (
    GraphError,
    TaskGraph,
)

from devagent.orchestration.models import AgentId

from devagent.orchestration.state import (
    TaskOutput,
    TaskState,
    TaskStatus,
)

from devagent.orchestration.tasks import (
    MAX_TASKS,
    TaskId,
)


MAX_MESSAGES = (
    MAX_TASKS * (MAX_TASKS - 1) // 2
)


class MessageBusError(ValueError):
    """Invalid message routing or publication."""


class MessageType(str, Enum):
    TASK_RESULT = "task_result"



class TaskResultPayload(BaseModel):
    """Inline result or artifact reference."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    output: TaskOutput | None = None

    artifact_ref: ArtifactRef | None = None

    @model_validator(mode="after")
    def validate_payload(self):

        if (
            (self.output is None)
            == (self.artifact_ref is None)
        ):

            raise ValueError(
                "provide exactly one message "
                "output or artifact reference"
            )

        if (
            self.output is not None
            and not self.output.strip()
        ):

            raise ValueError(
                "message output must not be empty"
            )

        return self


class AgentMessage(BaseModel):
    """Immutable message associated with workflow tasks."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    message_id: UUID = Field(
        default_factory=uuid4,
    )

    workflow_id: UUID

    sequence: int = Field(
        strict=True,
        gt=0,
    )

    message_type: MessageType = (
        MessageType.TASK_RESULT
    )

    sender_agent_id: AgentId
    recipient_agent_id: AgentId

    source_task_id: TaskId
    target_task_id: TaskId

    created_at: AwareDatetime = Field(
        default_factory=lambda: datetime.now(
            timezone.utc
        ),
    )

    payload: TaskResultPayload

    @field_validator("created_at")
    @classmethod
    def normalize_timestamp(cls, value):

        return value.astimezone(
            timezone.utc
        )


    @model_validator(mode="after")
    def validate_route(self):

        if self.source_task_id == self.target_task_id:

            raise ValueError(
                "message cannot target its source task"
            )

        reference = self.payload.artifact_ref

        if reference is not None:

            if (
                reference.workflow_id
                != self.workflow_id
                or reference.producer_task_id
                != self.source_task_id
                or reference.producer_agent_id
                != self.sender_agent_id
            ):

                raise ValueError(
                    "artifact provenance mismatch"
                )

        return self



class MessageBus:
    """Route committed task results along validated edges."""

    def __init__(
        self,
        graph: TaskGraph,
        *,
        max_messages: int = MAX_MESSAGES,
        artifact_store: ArtifactStore | None = None,
    ):

        if not isinstance(graph, TaskGraph):
            raise TypeError(
                "expected TaskGraph"
            )

        if (
            type(max_messages) is not int
            or not 0 <= max_messages <= MAX_MESSAGES
        ):
            raise ValueError(
                "invalid message capacity"
            )


        if artifact_store is not None:

            if (
                not isinstance(
                    artifact_store,
                    ArtifactStore,
                )
                or artifact_store.plan != graph.plan
                or len(artifact_store) != 0
            ):

                raise MessageBusError(
                    "artifact store does not match "
                    "a new message bus"
                )

        self._graph = graph

        self._artifact_store = artifact_store

        self._workflow_id = (
            artifact_store.workflow_id
            if artifact_store is not None
            else uuid4()
        )


        self._messages: list[AgentMessage] = []

        self._published: set[str] = set()

        self._max_messages = max_messages

        self._successors = {
            task_id: []
            for task_id in graph.topological_order()
        }

        for task in graph.plan.tasks:

            for dependency in task.depends_on:

                self._successors[dependency].append(
                    task.task_id
                )

        for targets in self._successors.values():
            targets.sort()

        required_capacity = sum(
            len(targets)
            for targets in self._successors.values()
        )

        if required_capacity > self._max_messages:

            raise MessageBusError(
                "workflow exceeds message capacity"
            )

    @property
    def workflow_id(self) -> UUID:
        return self._workflow_id

    def _require_task(self, task_id):

        try:
            return self._graph.get(task_id)

        except GraphError:

            raise MessageBusError(
                "unknown message task"
            ) from None

    def publish_result(
        self,
        state: TaskState,
    ) -> tuple[AgentMessage, ...]:
        """Publish one committed result to direct successors."""

        if not isinstance(state, TaskState):

            raise MessageBusError(
                "expected task state"
            )

        try:
            state = TaskState.model_validate(
                state.model_dump()
            )

        except ValidationError:

            raise MessageBusError(
                "invalid task state"
            ) from None

        source = self._require_task(
            state.task_id
        )

        if (
            state.status is not TaskStatus.COMPLETED
            or state.output is None
        ):

            raise MessageBusError(
                "only completed task results "
                "can be published"
            )

        if state.task_id in self._published:

            raise MessageBusError(
                "task result already published"
            )

        if not set(source.depends_on).issubset(
            self._published
        ):

            raise MessageBusError(
                "dependency results are missing"
            )

        targets = self._successors[
            state.task_id
        ]

        if (
            len(self._messages) + len(targets)
            > self._max_messages
        ):

            raise MessageBusError(
                "message capacity exceeded"
            )


        if self._artifact_store is None:

            payload = TaskResultPayload(
                output=state.output,
            )

        else:

            try:
                reference = self._artifact_store.commit(
                    state
                )

            except ArtifactStoreError:

                raise MessageBusError(
                    "artifact publication failed"
                ) from None

            payload = TaskResultPayload(
                artifact_ref=reference,
            )


        pending = []

        for target_id in targets:

            target = self._require_task(
                target_id
            )

            message = AgentMessage(
                workflow_id=self._workflow_id,
                sequence=(
                    len(self._messages)
                    + len(pending)
                    + 1
                ),
                sender_agent_id=source.agent_id,
                recipient_agent_id=target.agent_id,
                source_task_id=source.task_id,
                target_task_id=target.task_id,
                payload=payload,
            )

            pending.append(message)

        # publish only after all messages are constructed
        self._messages.extend(pending)

        self._published.add(
            state.task_id
        )

        return tuple(pending)

    def inbox(
        self,
        task_id: str,
    ) -> tuple[AgentMessage, ...]:
        """Return messages addressed to a specific task."""

        self._require_task(task_id)

        return tuple(
            message
            for message in self._messages
            if message.target_task_id == task_id
        )

    def history(
        self,
    ) -> tuple[AgentMessage, ...]:
        """Return ordered workflow message history."""

        return tuple(
            self._messages
        )

    def __len__(self) -> int:

        return len(self._messages)
