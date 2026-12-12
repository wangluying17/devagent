import pytest

from devagent.memory.recovery import (
    InvalidRecoveryState,
    OperationOutcome,
    RecoveryAction,
    classify_operation,
)


@pytest.mark.parametrize(
    ("started", "outcome", "expected"),
    [
        (
            False,
            OperationOutcome.NO_RESULT,
            RecoveryAction.PENDING,
        ),
        (
            True,
            OperationOutcome.NO_RESULT,
            RecoveryAction.RECONCILIATION_REQUIRED,
        ),
        (
            True,
            OperationOutcome.COMMITTED_RESULT,
            RecoveryAction.REUSE_RESULT,
        ),
        (
            True,
            OperationOutcome.COMMITTED_FAILURE,
            RecoveryAction.REVIEW_FAILURE,
        ),
    ],
)
def test_classify_operation(started, outcome, expected):
    action = classify_operation(
        started=started,
        outcome=outcome,
    )

    assert action == expected


@pytest.mark.parametrize(
    "outcome",
    [
        OperationOutcome.COMMITTED_RESULT,
        OperationOutcome.COMMITTED_FAILURE,
    ],
)
def test_outcome_without_start_is_rejected(outcome):
    with pytest.raises(InvalidRecoveryState):
        classify_operation(
            started=False,
            outcome=outcome,
        )


def test_invalid_started_type():
    with pytest.raises(TypeError):
        classify_operation(
            started=1,
            outcome=OperationOutcome.NO_RESULT,
        )


def test_invalid_outcome_type():
    with pytest.raises(TypeError):
        classify_operation(
            started=True,
            outcome="no_result",
        )