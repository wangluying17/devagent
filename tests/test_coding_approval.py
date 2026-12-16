from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from devagent.coding.approval import (
    ApprovalAction,
    ApprovalError,
    ApprovalGate,
    ApprovalState,
    operation_digest,
)
from devagent.coding.models import CodingMode


DIGEST = "a" * 64


@pytest.fixture
def gate(tmp_path):

    return ApprovalGate(
        tmp_path,
        CodingMode.REPAIR,
        uuid4(),
    )


def approve_patch(gate):

    request = gate.request(
        ApprovalAction.APPLY_PATCH,
        DIGEST,
    )

    gate.approve(
        request.request_id,
        confirmation=request.confirmation,
    )

    return request


def test_deterministic_digest():

    assert operation_digest(
        {"a": 1, "b": 2}
    ) == operation_digest(
        {"b": 2, "a": 1}
    )

    assert operation_digest(
        {"a": 1}
    ) != operation_digest(
        {"a": 2}
    )


def test_approval_lifecycle(gate):

    request = gate.request(
        ApprovalAction.APPLY_PATCH,
        DIGEST,
    )

    assert request.state is ApprovalState.PENDING

    approved = gate.approve(
        request.request_id,
        confirmation=request.confirmation,
    )

    assert approved.state is ApprovalState.APPROVED

    consumed = gate.consume(
        request.request_id,
        action=ApprovalAction.APPLY_PATCH,
        digest=DIGEST,
    )

    assert consumed.state is ApprovalState.CONSUMED


def test_pending_cannot_execute(gate):

    request = gate.request(
        ApprovalAction.RUN_TESTS,
        DIGEST,
    )

    with pytest.raises(ApprovalError):

        gate.consume(
            request.request_id,
            action=ApprovalAction.RUN_TESTS,
            digest=DIGEST,
        )


def test_wrong_confirmation(gate):

    request = gate.request(
        ApprovalAction.APPLY_PATCH,
        DIGEST,
    )

    with pytest.raises(ApprovalError):

        gate.approve(
            request.request_id,
            confirmation="yes",
        )

    assert (
        gate.inspect(request.request_id).state
        is ApprovalState.PENDING
    )


def test_approval_is_single_use(gate):

    request = approve_patch(gate)

    gate.consume(
        request.request_id,
        action=ApprovalAction.APPLY_PATCH,
        digest=DIGEST,
    )

    with pytest.raises(ApprovalError):

        gate.consume(
            request.request_id,
            action=ApprovalAction.APPLY_PATCH,
            digest=DIGEST,
        )


def test_denied_approval_cannot_execute(gate):

    request = approve_patch(gate)

    gate.deny(request.request_id)

    assert (
        gate.inspect(request.request_id).state
        is ApprovalState.DENIED
    )

    with pytest.raises(ApprovalError):

        gate.consume(
            request.request_id,
            action=ApprovalAction.APPLY_PATCH,
            digest=DIGEST,
        )


@pytest.mark.parametrize(
    "approved",
    [False, True],
)
def test_expired_request(
    tmp_path,
    approved,
):

    now = [100.0]

    gate = ApprovalGate(
        tmp_path,
        CodingMode.REPAIR,
        uuid4(),
        ttl_seconds=5,
        clock=lambda: now[0],
    )

    request = gate.request(
        ApprovalAction.APPLY_PATCH,
        DIGEST,
    )

    if approved:

        gate.approve(
            request.request_id,
            confirmation=request.confirmation,
        )

    now[0] = 106

    assert (
        gate.inspect(request.request_id).state
        is ApprovalState.EXPIRED
    )

    with pytest.raises(ApprovalError):

        gate.consume(
            request.request_id,
            action=ApprovalAction.APPLY_PATCH,
            digest=DIGEST,
        )


def test_wrong_action(gate):

    request = approve_patch(gate)

    with pytest.raises(ApprovalError):

        gate.consume(
            request.request_id,
            action=ApprovalAction.RUN_TESTS,
            digest=DIGEST,
        )


def test_wrong_digest(gate):

    request = approve_patch(gate)

    with pytest.raises(ApprovalError):

        gate.consume(
            request.request_id,
            action=ApprovalAction.APPLY_PATCH,
            digest="b" * 64,
        )


def test_unknown_request(gate):

    with pytest.raises(ApprovalError):
        gate.inspect(uuid4())


def test_cross_run_approval(
    gate,
    tmp_path,
):

    request = approve_patch(gate)

    other_gate = ApprovalGate(
        tmp_path,
        CodingMode.REPAIR,
        uuid4(),
    )

    with pytest.raises(ApprovalError):

        other_gate.consume(
            request.request_id,
            action=ApprovalAction.APPLY_PATCH,
            digest=DIGEST,
        )


@pytest.mark.parametrize(
    ("mode", "action", "allowed"),
    [
        (
            CodingMode.ANALYZE,
            ApprovalAction.APPLY_PATCH,
            False,
        ),
        (
            CodingMode.ANALYZE,
            ApprovalAction.RUN_TESTS,
            False,
        ),
        (
            CodingMode.PATCH,
            ApprovalAction.APPLY_PATCH,
            True,
        ),
        (
            CodingMode.PATCH,
            ApprovalAction.RUN_TESTS,
            False,
        ),
        (
            CodingMode.REPAIR,
            ApprovalAction.APPLY_PATCH,
            True,
        ),
        (
            CodingMode.REPAIR,
            ApprovalAction.RUN_TESTS,
            True,
        ),
    ],
)
def test_mode_permissions(
    tmp_path,
    mode,
    action,
    allowed,
):

    gate = ApprovalGate(
        tmp_path,
        mode,
        uuid4(),
    )

    if allowed:

        request = gate.request(
            action,
            DIGEST,
        )

        assert (
            request.state
            is ApprovalState.PENDING
        )

    else:

        with pytest.raises(ApprovalError):

            gate.request(
                action,
                DIGEST,
            )


@pytest.mark.parametrize(
    "ttl",
    [0, -1, 3601, True, 1.5],
)
def test_invalid_ttl(
    tmp_path,
    ttl,
):

    with pytest.raises(ValueError):

        ApprovalGate(
            tmp_path,
            CodingMode.REPAIR,
            uuid4(),
            ttl_seconds=ttl,
        )


@pytest.mark.parametrize(
    "digest",
    ["", "abc", "g" * 64, None],
)
def test_invalid_digest(
    gate,
    digest,
):

    with pytest.raises(ApprovalError):

        gate.request(
            ApprovalAction.APPLY_PATCH,
            digest,
        )


def test_audit_history(gate):

    request = approve_patch(gate)

    gate.consume(
        request.request_id,
        action=ApprovalAction.APPLY_PATCH,
        digest=DIGEST,
    )

    events = gate.audit_events()

    assert [
        event.state for event in events
    ] == [
        ApprovalState.PENDING,
        ApprovalState.APPROVED,
        ApprovalState.CONSUMED,
    ]

    assert all(
        event.run_id == gate.run_id
        for event in events
    )


def test_concurrent_consumption(gate):

    request = approve_patch(gate)

    def consume():

        try:

            gate.consume(
                request.request_id,
                action=ApprovalAction.APPLY_PATCH,
                digest=DIGEST,
            )

            return True

        except ApprovalError:
            return False

    with ThreadPoolExecutor(
        max_workers=8
    ) as executor:

        results = list(
            executor.map(
                lambda _: consume(),
                range(8),
            )
        )

    assert sum(results) == 1


def test_replaced_workspace(tmp_path):

    workspace = tmp_path / "workspace"
    workspace.mkdir()

    gate = ApprovalGate(
        workspace,
        CodingMode.REPAIR,
        uuid4(),
    )

    request = approve_patch(gate)

    workspace.rename(
        tmp_path / "old-workspace"
    )

    workspace.mkdir()

    with pytest.raises(
        ApprovalError,
        match="workspace identity changed",
    ):

        gate.consume(
            request.request_id,
            action=ApprovalAction.APPLY_PATCH,
            digest=DIGEST,
        )