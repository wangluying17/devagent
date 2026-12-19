from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from pydantic import ValidationError

from devagent.service.approvals import (
    ApprovalConflict,
    ApprovalDecision,
    ApprovalOperation,
    ApprovalState,
    cancel_approval,
    consume_approval,
    create_approval,
    expire_approval,
    resolve_approval,
)


NOW = datetime(
    2026,
    1,
    1,
    tzinfo=timezone.utc,
)

TICK = 100.0

DIGEST = "a" * 64
OTHER_DIGEST = "b" * 64


@pytest.fixture
def ticket():

    return create_approval(
        task_id=uuid4(),
        operation=ApprovalOperation.APPLY_PATCH,
        operation_digest=DIGEST,
        preview="synthetic patch preview",
        ttl_seconds=30,
        now=NOW,
        tick=TICK,
    )


@pytest.fixture
def approve():

    return ApprovalDecision(
        decision="approve",
        operation_digest=DIGEST,
    )


def test_create_approval(ticket):

    assert (
        ticket.view.state
        is ApprovalState.PENDING
    )

    assert ticket.view.operation_digest == DIGEST

    assert (
        ticket.view.expires_at
        == NOW + timedelta(seconds=30)
    )

    assert ticket.deadline == 130.0


def test_approve(ticket, approve):

    result = resolve_approval(
        ticket,
        approve,
        now=NOW + timedelta(seconds=1),
        tick=101.0,
    )

    assert (
        result.view.state
        is ApprovalState.APPROVED
    )

    assert (
        ticket.view.state
        is ApprovalState.PENDING
    )


def test_deny(ticket):

    decision = ApprovalDecision(
        decision="deny",
        operation_digest=DIGEST,
    )

    result = resolve_approval(
        ticket,
        decision,
        now=NOW,
        tick=TICK,
    )

    assert (
        result.view.state
        is ApprovalState.DENIED
    )


def test_digest_mismatch(ticket):

    decision = ApprovalDecision(
        decision="approve",
        operation_digest=OTHER_DIGEST,
    )

    with pytest.raises(ApprovalConflict):

        resolve_approval(
            ticket,
            decision,
            now=NOW,
            tick=TICK,
        )

    assert (
        ticket.view.state
        is ApprovalState.PENDING
    )


def test_duplicate_decision(ticket, approve):

    approved = resolve_approval(
        ticket,
        approve,
        now=NOW,
        tick=TICK,
    )

    with pytest.raises(ApprovalConflict):

        resolve_approval(
            approved,
            approve,
            now=NOW,
            tick=TICK,
        )


def test_approval_before_deadline(ticket):

    result = expire_approval(
        ticket,
        now=NOW,
        tick=129.9,
    )

    assert result is ticket


def test_approval_at_deadline(ticket):

    result = expire_approval(
        ticket,
        now=NOW + timedelta(seconds=30),
        tick=130.0,
    )

    assert (
        result.view.state
        is ApprovalState.EXPIRED
    )


def test_late_approval(ticket, approve):

    result = resolve_approval(
        ticket,
        approve,
        now=NOW,
        tick=131.0,
    )

    assert (
        result.view.state
        is ApprovalState.EXPIRED
    )


def test_consume_approved(ticket, approve):

    approved = resolve_approval(
        ticket,
        approve,
        now=NOW,
        tick=TICK,
    )

    consumed = consume_approval(
        approved,
        operation_digest=DIGEST,
        now=NOW,
        tick=TICK,
    )

    assert (
        consumed.view.state
        is ApprovalState.CONSUMED
    )

    assert (
        approved.view.state
        is ApprovalState.APPROVED
    )


def test_pending_cannot_be_consumed(ticket):

    with pytest.raises(ApprovalConflict):

        consume_approval(
            ticket,
            operation_digest=DIGEST,
            now=NOW,
            tick=TICK,
        )


def test_approved_can_expire_before_consumption(
    ticket,
    approve,
):

    approved = resolve_approval(
        ticket,
        approve,
        now=NOW,
        tick=TICK,
    )

    result = consume_approval(
        approved,
        operation_digest=DIGEST,
        now=NOW,
        tick=130.0,
    )

    assert (
        result.view.state
        is ApprovalState.EXPIRED
    )


def test_consume_only_once(ticket, approve):

    approved = resolve_approval(
        ticket,
        approve,
        now=NOW,
        tick=TICK,
    )

    consumed = consume_approval(
        approved,
        operation_digest=DIGEST,
        now=NOW,
        tick=TICK,
    )

    with pytest.raises(ApprovalConflict):

        consume_approval(
            consumed,
            operation_digest=DIGEST,
            now=NOW,
            tick=TICK,
        )


def test_consume_with_wrong_digest(
    ticket,
    approve,
):

    approved = resolve_approval(
        ticket,
        approve,
        now=NOW,
        tick=TICK,
    )

    with pytest.raises(ApprovalConflict):

        consume_approval(
            approved,
            operation_digest=OTHER_DIGEST,
            now=NOW,
            tick=TICK,
        )


def test_cancel_pending(ticket):

    cancelled = cancel_approval(
        ticket,
        now=NOW,
        tick=TICK,
    )

    assert (
        cancelled.view.state
        is ApprovalState.CANCELLED
    )

    assert cancel_approval(
        cancelled,
        now=NOW,
        tick=TICK,
    ) is cancelled


def test_cancel_approved_before_consumption(
    ticket,
    approve,
):

    approved = resolve_approval(
        ticket,
        approve,
        now=NOW,
        tick=TICK,
    )

    cancelled = cancel_approval(
        approved,
        now=NOW,
        tick=TICK,
    )

    assert (
        cancelled.view.state
        is ApprovalState.CANCELLED
    )

    with pytest.raises(ApprovalConflict):

        consume_approval(
            cancelled,
            operation_digest=DIGEST,
            now=NOW,
            tick=TICK,
        )


@pytest.mark.parametrize(
    "ttl",
    [
        0,
        -1,
        601,
        True,
        1.5,
    ],
)
def test_invalid_ttl(ttl):

    with pytest.raises(ValueError):

        create_approval(
            task_id=uuid4(),
            operation=ApprovalOperation.RUN_TESTS,
            operation_digest=DIGEST,
            preview="synthetic tests",
            ttl_seconds=ttl,
            now=NOW,
            tick=TICK,
        )


@pytest.mark.parametrize(
    "preview",
    [
        "",
        "   ",
        "a" * 8193,
        "测" * 3000,
        "\x00unsafe",
        "\x1b[31munsafe",
        "\u202eunsafe",
    ],
)
def test_invalid_preview(preview):

    with pytest.raises(ValidationError):

        create_approval(
            task_id=uuid4(),
            operation=ApprovalOperation.APPLY_PATCH,
            operation_digest=DIGEST,
            preview=preview,
            ttl_seconds=30,
            now=NOW,
            tick=TICK,
        )


@pytest.mark.parametrize(
    "payload",
    [
        {
            "decision": "yes",
            "operation_digest": DIGEST,
        },
        {
            "decision": "approve",
            "operation_digest": "invalid",
        },
        {
            "decision": "approve",
            "operation_digest": DIGEST,
            "extra": True,
        },
    ],
)
def test_invalid_decision(payload):

    with pytest.raises(ValidationError):

        ApprovalDecision.model_validate(
            payload
        )


def test_approval_view_is_immutable(ticket):

    with pytest.raises(ValidationError):

        ticket.view.state = (
            ApprovalState.APPROVED
        )


def test_naive_datetime_rejected(ticket):

    with pytest.raises(ValueError):

        expire_approval(
            ticket,
            now=NOW.replace(tzinfo=None),
            tick=TICK,
        )


@pytest.mark.parametrize(
    "tick",
    [
        -1,
        True,
        float("inf"),
        float("nan"),
    ],
)
def test_invalid_monotonic_clock(
    ticket,
    tick,
):

    with pytest.raises(ValueError):

        expire_approval(
            ticket,
            now=NOW,
            tick=tick,
        )
