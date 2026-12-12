from collections.abc import Sequence
from enum import Enum

from devagent.memory.models import (
    Checkpoint,
    EventType,
    ExecutionEvent,
)
from devagent.memory.recovery import InvalidRecoveryState


class CheckpointHistoryStatus(str, Enum):
    AT_TIP = "at_tip"
    HAS_LATER_EVENTS = "has_later_events"


def assess_checkpoint_history(
    *,
    checkpoint: Checkpoint,
    events: Sequence[ExecutionEvent],
) -> CheckpointHistoryStatus:
    """assess an ordered event suffix starting at the checkpoint."""

    anchor_sequence = checkpoint.sequence

    if type(anchor_sequence) is not int or anchor_sequence <= 0:
        raise InvalidRecoveryState(
            "invalid checkpoint sequence"
        )

    if not events:
        raise InvalidRecoveryState(
            "checkpoint event is missing"
        )

    expected_sequence = anchor_sequence

    for event in events:

        if event.run_id != checkpoint.run_id:
            raise InvalidRecoveryState(
                "event belongs to a different run"
            )

        if type(event.sequence) is not int:
            raise InvalidRecoveryState(
                "invalid event sequence type"
            )

        if event.sequence != expected_sequence:
            raise InvalidRecoveryState(
                "event history is missing, duplicated or unordered"
            )

        expected_sequence += 1

    if events[0].event_type is not EventType.CHECKPOINT_CREATED:
        raise InvalidRecoveryState(
            "checkpoint anchor has an invalid event type"
        )

    if len(events) > 1:
        return CheckpointHistoryStatus.HAS_LATER_EVENTS

    return CheckpointHistoryStatus.AT_TIP