from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from devagent.memory.models import Run, RunStatus
from devagent.runtime.state import (
    InvalidStateTransition,
    RecoveryAuthorization,
    RecoveryNotAuthorized,
    allowed_transitions,
    can_transition,
    is_terminal,
    transition_run,
)


START = datetime(2025, 1, 1, tzinfo=timezone.utc)
NEXT = START + timedelta(seconds=1)


def make_run(status=RunStatus.PENDING):
    return Run(session_id=uuid4(), task="Review the code", workspace="workspace", status=status,
               created_at=START, updated_at=START)


def authorization(run, **changes):
    # synthetic attestations only: this test performs no real recovery checks
    values = {
        "run_id": run.run_id,
        "run_version": run.version,
        "executor_quiescence": "synthetic-executor-check",
        "external_operations_quiescence": "synthetic-operation-check",
        "exclusive_ownership": "synthetic-ownership-check",
        "workspace_and_config": "synthetic-workspace-check",
        "checkpoint_integrity": "synthetic-checkpoint-check",
        "uncertain_side_effects": "synthetic-side-effect-check",
    }
    return RecoveryAuthorization(**(values | changes))


EXPECTED = {
    RunStatus.PENDING: {RunStatus.RUNNING, RunStatus.FAILED, RunStatus.INTERRUPTED},
    RunStatus.RUNNING: {RunStatus.WAITING_TOOL, RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.INTERRUPTED},
    RunStatus.WAITING_TOOL: {RunStatus.RUNNING, RunStatus.FAILED, RunStatus.INTERRUPTED},
    RunStatus.INTERRUPTED: {RunStatus.RUNNING, RunStatus.FAILED},
    RunStatus.COMPLETED: set(),
    RunStatus.FAILED: set(),
}


@pytest.mark.parametrize("source", list(RunStatus))
@pytest.mark.parametrize("destination", list(RunStatus))
def test_all_transition_combinations(source, destination):
    run = make_run(source)
    before = run.model_dump()
    allowed = destination in EXPECTED[source]
    assert allowed_transitions(source) == frozenset(EXPECTED[source])
    assert is_terminal(source) == (source in {RunStatus.COMPLETED, RunStatus.FAILED})
    assert can_transition(source, destination) is allowed
    if allowed:
        result = transition_run(run, destination, now=NEXT, recovery=authorization(run))
        assert result.status == destination
        assert result.version == run.version + 1
        assert result.updated_at == NEXT
        assert result.run_id == run.run_id
    else:
        with pytest.raises(InvalidStateTransition):
            transition_run(run, destination, now=NEXT, recovery=authorization(run))
    assert run.model_dump() == before


def test_recovery_is_logically_allowed_but_requires_matching_attestations():
    run = make_run(RunStatus.INTERRUPTED)
    assert can_transition(run.status, RunStatus.RUNNING)
    for recovery in (None, True, authorization(run, run_id=uuid4()), authorization(run, run_version=run.version + 1)):
        with pytest.raises(RecoveryNotAuthorized):
            transition_run(run, RunStatus.RUNNING, recovery=recovery, now=NEXT)
    assert run.status is RunStatus.INTERRUPTED
    assert transition_run(run, RunStatus.RUNNING, recovery=authorization(run), now=NEXT).status is RunStatus.RUNNING


@pytest.mark.parametrize("field", [
    "executor_quiescence", "external_operations_quiescence", "exclusive_ownership",
    "workspace_and_config", "checkpoint_integrity", "uncertain_side_effects",
])
def test_missing_recovery_check_is_not_authorization(field):
    with pytest.raises(ValueError):
        authorization(make_run(RunStatus.INTERRUPTED), **{field: "  "})


@pytest.mark.parametrize("now", [
    datetime(2025, 1, 1),
    datetime(2025, 1, 1, tzinfo=timezone(timedelta(hours=1))),
    START - timedelta(microseconds=1),
    "2025-01-01T00:00:00Z",
])
def test_invalid_transition_time_is_rejected(now):
    run = make_run()
    with pytest.raises(ValueError):
        transition_run(run, RunStatus.RUNNING, now=now)
    assert run.status is RunStatus.PENDING
    assert run.version == 0


def test_invalid_status_types_and_authorization_inputs():
    with pytest.raises(TypeError):
        can_transition("PENDING", RunStatus.RUNNING)
    with pytest.raises(TypeError):
        allowed_transitions("PENDING")
    with pytest.raises(TypeError):
        transition_run(make_run(), "RUNNING")
    with pytest.raises(TypeError):
        authorization(make_run(), run_id="not-a-uuid")
    for bad in (-1, True, "1"):
        with pytest.raises(ValueError):
            authorization(make_run(), run_version=bad)


def test_equal_timestamp_is_allowed_and_version_orders_transitions():
    run = make_run()
    result = transition_run(run, RunStatus.RUNNING, now=START)
    assert result.updated_at == run.updated_at
    assert result.version == run.version + 1
