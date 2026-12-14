from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from uuid import UUID

from devagent.memory.event_lifecycle import validate_event
from devagent.memory.models import (
    Checkpoint,
    EventType,
    ExecutionEvent,
    Run,
)
from devagent.memory.recovery import (
    InvalidRecoveryState,
    OperationOutcome,
    RecoveryAction,
    classify_operation,
)
from devagent.memory.recovery_history import (
    assess_checkpoint_history,
)
from devagent.memory.recovery_rounds import (
    ModelRoundBudget,
    recover_model_round_budget,
)
from devagent.runtime.metrics import TokenUsage


@dataclass(frozen=True)
class RecoveredModelRound:
    round_number: int
    operation_id: UUID
    action: RecoveryAction
    usage: TokenUsage | None = None
    response: dict | None = field(
        default=None,
        repr=False,
    )


@dataclass(frozen=True)
class ModelRecoveryReport:
    budget: ModelRoundBudget
    rounds: tuple[RecoveredModelRound, ...]

    @property
    def measured_rounds(self) -> int:
        return sum(
            item.usage is not None
            for item in self.rounds
        )

    @property
    def unknown_usage_rounds(self) -> int:
        return (
            self.budget.attempted_rounds
            - self.measured_rounds
        )

    @property
    def usage_complete(self) -> bool:
        return (
            self.budget.attempted_rounds > 0
            and self.unknown_usage_rounds == 0
        )

    @property
    def known_usage(self) -> TokenUsage | None:
        # aggregate known measurements only
        usages = [
            item.usage
            for item in self.rounds
            if item.usage is not None
        ]

        if not usages:
            return None

        return TokenUsage(
            prompt_tokens=sum(
                usage.prompt_tokens
                for usage in usages
            ),
            completion_tokens=sum(
                usage.completion_tokens
                for usage in usages
            ),
            total_tokens=sum(
                usage.total_tokens
                for usage in usages
            ),
        )

    @property
    def requires_reconciliation(self) -> bool:
        return any(
            item.action
            == RecoveryAction.RECONCILIATION_REQUIRED
            for item in self.rounds
        )


def recover_model_operations(
    *,
    run: Run,
    checkpoint: Checkpoint,
    events: Sequence[ExecutionEvent],
) -> ModelRecoveryReport:
    """recover model operations from a complete event prefix."""

    # validate checkpoint integrity and original round budget
    budget = recover_model_round_budget(
        run=run,
        checkpoint=checkpoint,
    )

    # require the full event prefix through the checkpoint
    if len(events) != checkpoint.through_seq:
        raise InvalidRecoveryState(
            "incomplete or newer event history"
        )

    for expected_seq, event in enumerate(events, 1):
        if event.run_id != run.run_id:
            raise InvalidRecoveryState(
                "event belongs to a different run"
            )

        if event.seq != expected_seq:
            raise InvalidRecoveryState(
                "invalid recovery event sequence"
            )

        validate_event(event)

    # validate the checkpoint anchor and identifier
    assess_checkpoint_history(
        checkpoint=checkpoint,
        events=events[-1:],
    )

    # build expected model events from committed responses
    expected = []

    for number, operation_id in enumerate(
        checkpoint.model_operation_ids,
        1,
    ):
        op_id = UUID(operation_id)

        expected.extend([
            (EventType.MODEL_STARTED, number, op_id),
            (EventType.MODEL_FINISHED, number, op_id),
        ])

    # an unresolved model request consumes one round
    if checkpoint.execution_cursor == "model_in_flight":
        expected.append(
            (
                EventType.MODEL_STARTED,
                budget.attempted_rounds,
                checkpoint.in_flight_operation_id,
            )
        )

    model_events = [
        event
        for event in events
        if event.event_type in {
            EventType.MODEL_STARTED,
            EventType.MODEL_FINISHED,
            EventType.MODEL_FAILED,
        }
    ]

    if any(
        event.event_type == EventType.MODEL_FAILED
        for event in model_events
    ):
        raise InvalidRecoveryState(
            "failed model operation requires reconciliation"
        )

    actual = [
        (
            event.event_type,
            event.round_number,
            event.operation_id,
        )
        for event in model_events
    ]

    if actual != expected:
        raise InvalidRecoveryState(
            "model event history does not match checkpoint"
        )

    # index finished events by their unique operation ids
    finished_events = {
        event.operation_id: event
        for event in model_events
        if event.event_type == EventType.MODEL_FINISHED
    }

    recovered = []

    for number, operation_id in enumerate(
        checkpoint.model_operation_ids,
        1,
    ):
        op_id = UUID(operation_id)
        index = number - 1

        stored_usage = checkpoint.round_metrics[index]["usage"]

        finished = finished_events[op_id]

        # reject conflicting usage projections
        if (
            "usage" in finished.payload
            and finished.payload["usage"] != stored_usage
        ):
            raise InvalidRecoveryState(
                "model usage does not match checkpoint"
            )

        usage = (
            TokenUsage(**stored_usage)
            if stored_usage is not None
            else None
        )

        recovered.append(
            RecoveredModelRound(
                round_number=number,
                operation_id=op_id,
                action=classify_operation(
                    started=True,
                    outcome=OperationOutcome.COMMITTED_RESULT,
                ),
                usage=usage,
                response=deepcopy(
                    checkpoint.committed_model_responses[index]
                ),
            )
        )

    # keep unresolved requests without inventing usage
    if checkpoint.execution_cursor == "model_in_flight":
        recovered.append(
            RecoveredModelRound(
                round_number=budget.attempted_rounds,
                operation_id=checkpoint.in_flight_operation_id,
                action=classify_operation(
                    started=True,
                    outcome=OperationOutcome.NO_RESULT,
                ),
                usage=None,
                response=None,
            )
        )

    return ModelRecoveryReport(
        budget=budget,
        rounds=tuple(recovered),
    )