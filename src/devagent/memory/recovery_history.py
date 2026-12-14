from collections.abc import Sequence
from enum import Enum
from uuid import UUID

from devagent.memory.models import (
    Checkpoint,
    EventType,
    ExecutionEvent,
)
from devagent.memory.recovery import InvalidRecoveryState
from devagent.memory.store import ExecutionStore


class CheckpointHistoryStatus(str, Enum):
    AT_TIP = "at_tip"
    HAS_LATER_EVENTS = "has_later_events"


def assess_checkpoint_history(
    *,
    checkpoint: Checkpoint,
    events: Sequence[ExecutionEvent],
) -> CheckpointHistoryStatus:
    """validate an ordered event suffix starting at a checkpoint."""

    anchor_sequence = checkpoint.through_seq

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

        if type(event.seq) is not int:
            raise InvalidRecoveryState(
                "invalid event sequence type"
            )

        if event.seq != expected_sequence:
            raise InvalidRecoveryState(
                "event history is missing, duplicated or unordered"
            )

        expected_sequence += 1

    anchor = events[0]

    if anchor.event_type != EventType.CHECKPOINT_CREATED:
        raise InvalidRecoveryState(
            "checkpoint anchor has an invalid event type"
        )

    if anchor.payload.get("checkpoint_id") != str(
        checkpoint.checkpoint_id
    ):
        raise InvalidRecoveryState(
            "checkpoint anchor identifier mismatch"
        )

    if len(events) > 1:
        return CheckpointHistoryStatus.HAS_LATER_EVENTS

    return CheckpointHistoryStatus.AT_TIP


def inspect_checkpoint_history(
    store: ExecutionStore,
    run_id: UUID,
    *,
    page_size: int = 100,
    max_events: int = 1000,
) -> CheckpointHistoryStatus:
    """inspect persisted checkpoint history in one transaction."""

    if type(page_size) is not int or not 1 <= page_size <= 1000:
        raise ValueError("invalid event page size")

    if type(max_events) is not int or not 1 <= max_events <= 10000:
        raise ValueError("invalid event inspection limit")

    with store.transaction():

        # load the current run and latest checkpoint
        run = store.get_run(run_id)
        checkpoint = store.latest_checkpoint(run_id)

        if checkpoint is None:
            raise InvalidRecoveryState(
                "run has no persisted checkpoint"
            )

        latest = store.latest_event(run_id)

        if latest is None:
            raise InvalidRecoveryState(
                "run has no persisted events"
            )

        if latest.seq < checkpoint.through_seq:
            raise InvalidRecoveryState(
                "checkpoint is ahead of event history"
            )

        # bound the number of events inspected
        event_count = latest.seq - checkpoint.through_seq + 1

        if event_count > max_events:
            raise InvalidRecoveryState(
                "event history exceeds inspection limit"
            )

        events = []
        after_sequence = checkpoint.through_seq - 1

        # read every page up to the captured event boundary
        while after_sequence < latest.seq:

            page = store.list_events(
                run_id,
                after_sequence=after_sequence,
                limit=min(
                    page_size,
                    latest.seq - after_sequence,
                ),
            )

            if not page:
                raise InvalidRecoveryState(
                    "event history is incomplete"
                )

            if (
                page[-1].seq <= after_sequence
                or page[-1].seq > latest.seq
            ):
                raise InvalidRecoveryState(
                    "invalid event pagination boundary"
                )

            events.extend(page)
            after_sequence = page[-1].seq

        status = assess_checkpoint_history(
            checkpoint=checkpoint,
            events=events,
        )

        if (
            status == CheckpointHistoryStatus.AT_TIP
            and checkpoint.run_version != run.version
        ):
            raise InvalidRecoveryState(
                "checkpoint does not match current run version"
            )

        return status