from enum import Enum


class OperationOutcome(str, Enum):
    NO_RESULT = "no_result"
    COMMITTED_RESULT = "committed_result"
    COMMITTED_FAILURE = "committed_failure"


class RecoveryAction(str, Enum):
    PENDING = "pending"
    REUSE_RESULT = "reuse_result"
    REVIEW_FAILURE = "review_failure"
    RECONCILIATION_REQUIRED = "reconciliation_required"


class InvalidRecoveryState(ValueError):
    """raised when persisted operation evidence is inconsistent."""


def classify_operation(
    *,
    started: bool,
    outcome: OperationOutcome,
) -> RecoveryAction:
    """classify persisted operation evidence without executing actions."""

    if type(started) is not bool:
        raise TypeError("started must be a boolean")

    if not isinstance(outcome, OperationOutcome):
        raise TypeError("outcome must be an OperationOutcome")

    if not started:
        if outcome != OperationOutcome.NO_RESULT:
            raise InvalidRecoveryState(
                "operation has an outcome without a start record"
            )

        return RecoveryAction.PENDING

    if outcome == OperationOutcome.COMMITTED_RESULT:
        return RecoveryAction.REUSE_RESULT

    if outcome == OperationOutcome.COMMITTED_FAILURE:
        return RecoveryAction.REVIEW_FAILURE

    return RecoveryAction.RECONCILIATION_REQUIRED