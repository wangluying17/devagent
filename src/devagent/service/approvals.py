"""Approval decision models for the local agent service."""

import math
import unicodedata

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Literal
from uuid import UUID, uuid4

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


MAX_APPROVAL_PREVIEW_BYTES = 8192
MAX_APPROVAL_TTL_SECONDS = 600


class ApprovalError(RuntimeError):
    """Invalid approval operation."""


class ApprovalConflict(ApprovalError):
    """Approval state or operation digest conflict."""


class ApprovalState(str, Enum):

    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    EXPIRED = "expired"
    CANCELLED = "cancelled"
    CONSUMED = "consumed"


class ApprovalOperation(str, Enum):

    APPLY_PATCH = "apply_patch"
    RUN_TESTS = "run_tests"


class ApprovalDecision(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )

    decision: Literal["approve", "deny"]

    operation_digest: str = Field(
        min_length=64,
        max_length=64,
        pattern=r"^[0-9a-f]{64}$",
    )


class ApprovalView(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    approval_id: UUID
    task_id: UUID
    operation: ApprovalOperation
    state: ApprovalState

    operation_digest: str = Field(
        min_length=64,
        max_length=64,
        pattern=r"^[0-9a-f]{64}$",
    )

    preview: str = Field(
        min_length=1,
        max_length=MAX_APPROVAL_PREVIEW_BYTES,
    )

    created_at: AwareDatetime
    expires_at: AwareDatetime
    updated_at: AwareDatetime

    @field_validator("preview")
    @classmethod
    def validate_preview(cls, value):

        if not value.strip():
            raise ValueError(
                "approval preview is empty"
            )

        if (
            len(value.encode("utf-8"))
            > MAX_APPROVAL_PREVIEW_BYTES
        ):
            raise ValueError(
                "approval preview is too large"
            )

        if any(
            unicodedata.category(char)
            in {"Cc", "Cf"}
            and char not in {"\n", "\t"}
            for char in value
        ):
            raise ValueError(
                "unsafe approval preview"
            )

        return value


@dataclass(frozen=True)
class ApprovalTicket:
    """Internal approval record with monotonic expiration."""

    view: ApprovalView
    deadline: float


def _validate_clock(
    now: datetime,
    tick: float,
):

    if (
        now.tzinfo is None
        or now.utcoffset() is None
    ):
        raise ValueError(
            "timezone-aware timestamp required"
        )

    if (
        type(tick) not in {int, float}
        or not math.isfinite(tick)
        or tick < 0
    ):
        raise ValueError(
            "invalid monotonic timestamp"
        )

    return now.astimezone(timezone.utc)


def create_approval(
    *,
    task_id: UUID,
    operation: ApprovalOperation,
    operation_digest: str,
    preview: str,
    ttl_seconds: int,
    now: datetime,
    tick: float,
) -> ApprovalTicket:

    now = _validate_clock(now, tick)

    if (
        type(ttl_seconds) is not int
        or not 1 <= ttl_seconds
        <= MAX_APPROVAL_TTL_SECONDS
    ):
        raise ValueError(
            "invalid approval lifetime"
        )

    view = ApprovalView(
        approval_id=uuid4(),
        task_id=task_id,
        operation=operation,
        operation_digest=operation_digest,
        state=ApprovalState.PENDING,
        preview=preview,
        created_at=now,
        expires_at=(
            now + timedelta(seconds=ttl_seconds)
        ),
        updated_at=now,
    )

    return ApprovalTicket(
        view=view,
        deadline=tick + ttl_seconds,
    )


def _update_state(
    ticket: ApprovalTicket,
    state: ApprovalState,
    *,
    now: datetime,
) -> ApprovalTicket:

    payload = ticket.view.model_dump()

    payload.update(
        {
            "state": state,
            "updated_at": now,
        }
    )

    view = ApprovalView.model_validate(
        payload
    )

    return replace(
        ticket,
        view=view,
    )


def expire_approval(
    ticket: ApprovalTicket,
    *,
    now: datetime,
    tick: float,
) -> ApprovalTicket:

    now = _validate_clock(now, tick)

    if ticket.view.state not in {
        ApprovalState.PENDING,
        ApprovalState.APPROVED,
    }:
        return ticket

    if tick < ticket.deadline:
        return ticket

    return _update_state(
        ticket,
        ApprovalState.EXPIRED,
        now=now,
    )


def resolve_approval(
    ticket: ApprovalTicket,
    decision: ApprovalDecision,
    *,
    now: datetime,
    tick: float,
) -> ApprovalTicket:

    now = _validate_clock(now, tick)

    if (
        decision.operation_digest
        != ticket.view.operation_digest
    ):
        raise ApprovalConflict(
            "operation digest mismatch"
        )

    ticket = expire_approval(
        ticket,
        now=now,
        tick=tick,
    )

    if (
        ticket.view.state
        is ApprovalState.EXPIRED
    ):
        return ticket

    if (
        ticket.view.state
        is not ApprovalState.PENDING
    ):
        raise ApprovalConflict(
            "approval is not pending"
        )

    state = (
        ApprovalState.APPROVED
        if decision.decision == "approve"
        else ApprovalState.DENIED
    )

    return _update_state(
        ticket,
        state,
        now=now,
    )


def consume_approval(
    ticket: ApprovalTicket,
    *,
    operation_digest: str,
    now: datetime,
    tick: float,
) -> ApprovalTicket:

    now = _validate_clock(now, tick)

    if (
        operation_digest
        != ticket.view.operation_digest
    ):
        raise ApprovalConflict(
            "operation digest mismatch"
        )

    ticket = expire_approval(
        ticket,
        now=now,
        tick=tick,
    )

    if (
        ticket.view.state
        is ApprovalState.EXPIRED
    ):
        return ticket

    if (
        ticket.view.state
        is not ApprovalState.APPROVED
    ):
        raise ApprovalConflict(
            "approval cannot be consumed"
        )

    return _update_state(
        ticket,
        ApprovalState.CONSUMED,
        now=now,
    )


def cancel_approval(
    ticket: ApprovalTicket,
    *,
    now: datetime,
    tick: float,
) -> ApprovalTicket:

    now = _validate_clock(now, tick)

    ticket = expire_approval(
        ticket,
        now=now,
        tick=tick,
    )

    if ticket.view.state not in {
        ApprovalState.PENDING,
        ApprovalState.APPROVED,
    }:
        return ticket

    return _update_state(
        ticket,
        ApprovalState.CANCELLED,
        now=now,
    )
