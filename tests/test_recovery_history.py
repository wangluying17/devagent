from types import SimpleNamespace
from uuid import uuid4

import pytest

from devagent.memory.models import EventType
from devagent.memory.recovery import InvalidRecoveryState
from devagent.memory.recovery_history import (
    CheckpointHistoryStatus,
    assess_checkpoint_history,
)


@pytest.fixture
def run_id():
    return uuid4()


CHECKPOINT_ID = uuid4()


def make_checkpoint(run_id, sequence=5):
    return SimpleNamespace(
        run_id=run_id,
        checkpoint_id=CHECKPOINT_ID,
        through_seq=sequence,
    )


def make_event(
    run_id,
    sequence,
    event_type=EventType.CHECKPOINT_CREATED,
):
    return SimpleNamespace(
        run_id=run_id,
        seq=sequence,
        event_type=event_type,
        payload={
            "checkpoint_id": str(CHECKPOINT_ID),
        },
    )

def test_checkpoint_at_tip(run_id):
    checkpoint = make_checkpoint(run_id)

    events = [
        make_event(run_id, 5),
    ]

    result = assess_checkpoint_history(
        checkpoint=checkpoint,
        events=events,
    )

    assert result == CheckpointHistoryStatus.AT_TIP


def test_checkpoint_has_later_events(run_id):
    checkpoint = make_checkpoint(run_id)

    events = [
        make_event(run_id, 5),
        make_event(
            run_id,
            6,
            EventType.MODEL_STARTED,
        ),
    ]

    result = assess_checkpoint_history(
        checkpoint=checkpoint,
        events=events,
    )

    assert result == CheckpointHistoryStatus.HAS_LATER_EVENTS


@pytest.mark.parametrize(
    "sequence",
    [0, -1, True, "5"],
)
def test_invalid_checkpoint_sequence(run_id, sequence):
    checkpoint = make_checkpoint(run_id, sequence)

    with pytest.raises(InvalidRecoveryState):
        assess_checkpoint_history(
            checkpoint=checkpoint,
            events=[make_event(run_id, 5)],
        )


@pytest.mark.parametrize(
    "sequences",
    [
        [],
        [6],
        [5, 7],
        [5, 6, 6],
        [5, 6, 5],
        [5.0],
    ],
    ids=[
        "empty_history",
        "missing_anchor",
        "missing_event",
        "duplicate_event",
        "unordered_events",
        "invalid_sequence_type",
    ],
)
def test_invalid_event_history(run_id, sequences):
    checkpoint = make_checkpoint(run_id)

    events = [
        make_event(run_id, sequence)
        for sequence in sequences
    ]

    with pytest.raises(InvalidRecoveryState):
        assess_checkpoint_history(
            checkpoint=checkpoint,
            events=events,
        )


def test_wrong_anchor_event_type(run_id):
    checkpoint = make_checkpoint(run_id)

    events = [
        make_event(
            run_id,
            5,
            EventType.MODEL_STARTED,
        ),
    ]

    with pytest.raises(InvalidRecoveryState):
        assess_checkpoint_history(
            checkpoint=checkpoint,
            events=events,
        )


def test_anchor_belongs_to_different_run(run_id):
    checkpoint = make_checkpoint(run_id)

    events = [
        make_event(uuid4(), 5),
    ]

    with pytest.raises(InvalidRecoveryState):
        assess_checkpoint_history(
            checkpoint=checkpoint,
            events=events,
        )


def test_later_event_belongs_to_different_run(run_id):
    checkpoint = make_checkpoint(run_id)

    events = [
        make_event(run_id, 5),
        make_event(uuid4(), 6),
    ]

    with pytest.raises(InvalidRecoveryState):
        assess_checkpoint_history(
            checkpoint=checkpoint,
            events=events,
        )

def test_wrong_checkpoint_anchor_identifier(run_id):
    checkpoint = make_checkpoint(run_id)
    event = make_event(run_id, 5)

    event.payload["checkpoint_id"] = str(uuid4())

    with pytest.raises(InvalidRecoveryState):
        assess_checkpoint_history(
            checkpoint=checkpoint,
            events=[event],
        )