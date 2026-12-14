import subprocess
import sys
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from dataclasses import replace

from devagent.memory.recovery_takeover import (
    TakeoverApproval,
)
from devagent.memory.store import (
    IntegrityViolation,
    OwnershipConflict,
    VersionConflict,
)
from devagent.memory.checkpoint import (
    configuration_fingerprint,
)
from devagent.memory.models import (
    Checkpoint,
    ExecutionConfig,
    ExecutionEvent,
    EventType,
    Run,
    RunStatus,
    Session,
)
from devagent.memory.recovery import InvalidRecoveryState
from devagent.memory.recovery_config import (
    text_fingerprint,
)
from devagent.memory.recovery_plan import (
    NextAction,
    RecoveryBlocker,
    inspect_recovery_plan,
)
from devagent.memory.recovery_workspace import (
    workspace_fingerprint,
    verify_recovery_workspace,
)
from devagent.memory.sqlite_store import SQLiteStore
from devagent.runtime.state import transition_run


SYSTEM_PROMPT = "You are a coding assistant."

SCHEMA_DIGEST = text_fingerprint(
    "synthetic read_file schema"
)

USAGE = {
    "prompt_tokens": 7,
    "completion_tokens": 2,
    "total_tokens": 9,
}


def make_plan_case(
    store,
    tmp_path,
    *,
    scenario="before_model",
    max_steps=8,
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    (workspace / "main.py").write_text(
        "value = 1\n",
        encoding="utf-8",
    )

    workspace = workspace.resolve()

    config = ExecutionConfig(
        provider="fake",
        model="model",
        retrieval="none",
        tool_mode="local",
        tool_schema_fingerprint=SCHEMA_DIGEST,
    )

    session = Session()
    store.create_session(session)

    run = Run(
        session_id=session.session_id,
        task="inspect repository",
        workspace=str(workspace),
        execution_config=config,
        max_steps=max_steps,
    )

    def make_event(kind, **fields):
        return ExecutionEvent(
            run_id=run.run_id,
            seq=1,
            event_type=kind,
            **fields,
        )

    store.create_run_with_event(
        run,
        make_event(EventType.RUN_CREATED),
    )

    owner = uuid4()

    run = store.acquire_run(
        run.run_id,
        run.version,
        owner,
        datetime.now(timezone.utc)
        + timedelta(minutes=5),
    )

    run, _ = store.transition_run_with_event(
        transition_run(run, RunStatus.RUNNING),
        run.version,
        owner,
        run.owner_epoch,
        make_event(EventType.RUN_STARTED),
    )

    history = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": run.task,
        },
    ]

    manifest = {
        "provider": config.provider,
        "model": config.model,
        "retrieval": config.retrieval,
        "max_steps": run.max_steps,
        "token_budget": config.token_budget,
        "workspace_identifier": run.workspace,
        "system_prompt_digest": text_fingerprint(
            SYSTEM_PROMPT
        ),
        "skill_digest": None,
        "tool_schema_digest": SCHEMA_DIGEST,
        "embedding_model": None,
        "skill_identifier": None,
        "reserved_output_tokens": (
            config.reserved_output_tokens
        ),
    }

    content_fingerprint = workspace_fingerprint(
        workspace
    )

    def make_checkpoint(target, cursor, **updates):
        sequence = (
            store.latest_event(run.run_id).seq + 1
        )

        values = {
            "run_id": target.run_id,
            "through_seq": sequence,
            "checkpoint_sequence": sequence,
            "run_version": target.version,
            "run_status": target.status,
            "current_round": (
                target.attempted_model_rounds
            ),
            "execution_cursor": cursor,
            "configuration_fingerprint": (
                configuration_fingerprint(**manifest)
            ),
            "fingerprint_manifest": manifest,
            "workspace_fingerprint": (
                content_fingerprint
            ),
            "attempted_model_rounds": (
                target.attempted_model_rounds
            ),
            "completed_model_rounds": (
                target.completed_model_rounds
            ),
            "committed_tool_count": (
                target.committed_tool_results
            ),
            "max_steps": target.max_steps,
            "original_task": target.task,
            "original_system_prompt": SYSTEM_PROMPT,
            "raw_history": list(history),
        }

        return Checkpoint(**(values | updates))

    def persist(target, execution_event, cursor, **updates):
        nonlocal run

        checkpoint = store.save_checkpoint(
            make_checkpoint(
                target,
                cursor,
                **updates,
            ),
            run.version,
            owner,
            run.owner_epoch,
            run=target,
            event=execution_event,
            allow_sensitive=True,
        )

        run = store.get_run(run.run_id)

        return checkpoint

    checkpoint = store.save_checkpoint(
        make_checkpoint(
            run,
            "before_model",
        ),
        run.version,
        owner,
        run.owner_epoch,
        allow_sensitive=True,
    )

    current = {
        "current_config": config,
        "current_max_steps": max_steps,
        "workspace": workspace,
        "current_system_prompt": SYSTEM_PROMPT,
    }

    if scenario == "before_model":
        return run, checkpoint, current

    model_op = uuid4()
    tool_op = uuid4()

    target = run.model_copy(
        update={
            "version": run.version + 1,
            "attempted_model_rounds": 1,
        }
    )

    checkpoint = persist(
        target,
        make_event(
            EventType.MODEL_STARTED,
            operation_id=model_op,
            round_number=1,
        ),
        "model_in_flight",
        in_flight_operation_id=model_op,
    )

    if scenario == "model_in_flight":
        return run, checkpoint, current

    call = {
        "id": "read",
        "type": "function",
        "function": {
            "name": "read_file",
            "arguments": "{}",
        },
    }

    response = {
        "role": "assistant",
        "content": None,
        "tool_calls": [call],
    }

    history.append(response)

    common = {
        "model_operation_id": model_op,
        "model_operation_ids": [str(model_op)],
        "committed_model_responses": [response],
        "tool_operation_ids": {
            "1:read": str(tool_op),
        },
        "round_metrics": [
            {
                "round_number": 1,
                "usage": USAGE,
            }
        ],
        "usage": USAGE,
    }

    target = run.model_copy(
        update={
            "version": run.version + 1,
            "completed_model_rounds": 1,
        }
    )

    checkpoint = persist(
        target,
        make_event(
            EventType.MODEL_FINISHED,
            operation_id=model_op,
            round_number=1,
            payload={"usage": USAGE},
        ),
        "tools_pending",
        pending_tools=[call],
        **common,
    )

    if scenario == "tools_pending":
        return run, checkpoint, current

    target = transition_run(
        run,
        RunStatus.WAITING_TOOL,
    )

    checkpoint = persist(
        target,
        make_event(
            EventType.TOOL_STARTED,
            operation_id=tool_op,
            round_number=1,
            tool_call_id="read",
            payload={
                "tool_name": "read_file",
            },
        ),
        "tool_in_flight",
        in_flight_operation_id=tool_op,
        in_flight_tool_call_id="read",
        **common,
    )

    if scenario == "tool_in_flight":
        return run, checkpoint, current

    result = {
        "role": "tool",
        "tool_call_id": "read",
        "content": '{"ok":true,"data":"value = 1"}',
    }

    history.append(result)

    target = transition_run(
        run,
        RunStatus.RUNNING,
    ).model_copy(
        update={
            "committed_tool_results": 1,
        }
    )

    checkpoint = persist(
        target,
        make_event(
            EventType.TOOL_FINISHED,
            operation_id=tool_op,
            round_number=1,
            tool_call_id="read",
            payload={"outcome": "success"},
        ),
        "tool_results_committed",
        committed_tool_results=[result],
        **common,
    )

    return run, checkpoint, current


def expire_lease(monkeypatch, run):
    # control the inspection clock without changing storage
    monkeypatch.setattr(
        "devagent.memory.recovery_plan._utc_now",
        lambda: run.lease_until + timedelta(seconds=1),
    )


def test_recovery_plan_active_lease(tmp_path):
    with SQLiteStore(tmp_path / "plan.db") as store:
        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
        )

        plan = inspect_recovery_plan(
            store,
            run.run_id,
            **current,
        )

        assert plan.next_action == NextAction.CALL_MODEL

        assert plan.blockers == (
            RecoveryBlocker.ACTIVE_LEASE,
        )

        assert not plan.takeover_candidate
        assert not plan.execution_authorized
        assert plan.requires_manual_review


@pytest.mark.parametrize(
    ("scenario", "next_action", "blockers"),
    [
        (
            "before_model",
            NextAction.CALL_MODEL,
            (),
        ),
        (
            "model_in_flight",
            NextAction.NONE,
            (
                RecoveryBlocker.UNKNOWN_MODEL_OUTCOME,
            ),
        ),
        (
            "tools_pending",
            NextAction.EXECUTE_PENDING_TOOLS,
            (),
        ),
        (
            "tool_in_flight",
            NextAction.NONE,
            (
                RecoveryBlocker.UNKNOWN_TOOL_OUTCOME,
            ),
        ),
        (
            "tool_results_committed",
            NextAction.CALL_MODEL,
            (),
        ),
    ],
)
def test_recovery_plan_expired_lease(
    tmp_path,
    monkeypatch,
    scenario,
    next_action,
    blockers,
):
    path = tmp_path / "plan.db"

    with SQLiteStore(path) as store:
        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
            scenario=scenario,
        )

    expire_lease(monkeypatch, run)

    # reopen persisted state and inspect with pagination
    with SQLiteStore(path) as store:
        events_before = store.list_events(
            run.run_id,
            limit=1000,
        )

        plan = inspect_recovery_plan(
            store,
            run.run_id,
            page_size=1,
            **current,
        )

        assert plan.run_id == run.run_id
        assert plan.run_version == run.version
        assert plan.run_status == run.status
        assert plan.owner_id == run.owner_id
        assert plan.owner_epoch == run.owner_epoch

        assert plan.checkpoint_id == (
            checkpoint.checkpoint_id
        )

        assert plan.through_seq == checkpoint.through_seq

        assert plan.next_action == next_action
        assert plan.blockers == blockers

        assert plan.takeover_candidate == (
            not blockers
        )

        assert not plan.execution_authorized
        assert plan.requires_manual_review

        expected_attempted = (
            0
            if scenario == "before_model"
            else 1
        )

        assert plan.remaining_rounds == (
            run.max_steps - expected_attempted
        )

        if scenario == "tool_results_committed":
            assert len(
                plan.tool_report.reusable_tools
            ) == 1

            assert (
                plan.model_report.known_usage.total_tokens
                == 9
            )

        # recovery inspection must not modify storage
        assert store.get_run(run.run_id) == run

        assert store.latest_checkpoint(
            run.run_id
        ) == checkpoint

        assert store.list_events(
            run.run_id,
            limit=1000,
        ) == events_before


@pytest.mark.parametrize(
    "scenario",
    [
        "tools_pending",
        "tool_results_committed",
    ],
)
def test_recovery_plan_exhausted_budget(
    tmp_path,
    monkeypatch,
    scenario,
):
    with SQLiteStore(tmp_path / "plan.db") as store:
        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
            scenario=scenario,
            max_steps=1,
        )

        expire_lease(monkeypatch, run)

        plan = inspect_recovery_plan(
            store,
            run.run_id,
            **current,
        )

        assert plan.remaining_rounds == 0

        assert (
            RecoveryBlocker.MODEL_BUDGET_EXHAUSTED
            in plan.blockers
        )

        assert not plan.takeover_candidate
        assert not plan.execution_authorized


def test_recovery_plan_changed_configuration(tmp_path):
    with SQLiteStore(tmp_path / "plan.db") as store:
        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
        )

        current["current_config"] = (
            run.execution_config.model_copy(
                update={
                    "model": "changed-model",
                }
            )
        )

        with pytest.raises(
            InvalidRecoveryState,
            match="execution configuration has changed",
        ):
            inspect_recovery_plan(
                store,
                run.run_id,
                **current,
            )


def test_recovery_plan_changed_workspace(tmp_path):
    with SQLiteStore(tmp_path / "plan.db") as store:
        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
        )

        (current["workspace"] / "main.py").write_text(
            "value = 2\n",
            encoding="utf-8",
        )

        with pytest.raises(
            InvalidRecoveryState,
            match="workspace fingerprint mismatch",
        ):
            inspect_recovery_plan(
                store,
                run.run_id,
                **current,
            )


def test_recovery_plan_stale_checkpoint(tmp_path):
    with SQLiteStore(tmp_path / "plan.db") as store:
        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
        )

        store.append_event(
            ExecutionEvent(
                run_id=run.run_id,
                seq=1,
                event_type=EventType.MODEL_STARTED,
                round_number=1,
            ),
            run.owner_id,
            run.owner_epoch,
        )

        with pytest.raises(
            InvalidRecoveryState,
            match="current event boundary",
        ):
            inspect_recovery_plan(
                store,
                run.run_id,
                **current,
            )


def test_recovery_plan_event_limit(tmp_path):
    with SQLiteStore(tmp_path / "plan.db") as store:
        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
        )

        with pytest.raises(
            InvalidRecoveryState,
            match="recovery event limit exceeded",
        ):
            inspect_recovery_plan(
                store,
                run.run_id,
                max_events=1,
                **current,
            )


def test_recovery_plan_detects_concurrent_change(
    tmp_path,
    monkeypatch,
):
    path = tmp_path / "plan.db"

    with SQLiteStore(path) as store, SQLiteStore(path) as other:
        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
        )

        def change_during_inspection(**kwargs):
            verify_recovery_workspace(**kwargs)

            # simulate a second connection advancing the run
            other.append_event(
                ExecutionEvent(
                    run_id=run.run_id,
                    seq=1,
                    event_type=EventType.MODEL_STARTED,
                    round_number=1,
                ),
                run.owner_id,
                run.owner_epoch,
            )

        monkeypatch.setattr(
            "devagent.memory.recovery_plan.verify_recovery_workspace",
            change_during_inspection,
        )

        with pytest.raises(
            InvalidRecoveryState,
            match="state changed during recovery inspection",
        ):
            inspect_recovery_plan(
                store,
                run.run_id,
                **current,
            )


@pytest.mark.parametrize(
    "limits",
    [
        {"page_size": 0},
        {"max_events": True},
        {"max_events": 10001},
    ],
)
def test_recovery_plan_invalid_limits(
    tmp_path,
    limits,
):
    with SQLiteStore(tmp_path / "plan.db") as store:
        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
        )

        with pytest.raises(ValueError):
            inspect_recovery_plan(
                store,
                run.run_id,
                **limits,
                **current,
            )


def make_takeover_approval(run, checkpoint):
    # synthetic attestations for offline tests only
    return TakeoverApproval(
        run_id=run.run_id,
        run_version=run.version,
        previous_owner_id=run.owner_id,
        previous_owner_epoch=run.owner_epoch,
        checkpoint_id=checkpoint.checkpoint_id,
        through_seq=checkpoint.through_seq,
        new_owner_id=uuid4(),
        approved_until=(
            run.lease_until + timedelta(minutes=2)
        ),
        executor_quiescence="synthetic executor check",
        external_operations_quiescence=(
            "synthetic external operation check"
        ),
        uncertain_side_effects=(
            "synthetic side effect check"
        ),
    )


def freeze_takeover_clock(monkeypatch, run):
    # simulate an expired lease without real waiting
    timestamp = run.lease_until + timedelta(seconds=1)

    class FutureDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(
                timestamp.timestamp(),
                tz or timezone.utc,
            )

    monkeypatch.setattr(
        "devagent.memory.sqlite_store.datetime",
        FutureDatetime,
    )

    return FutureDatetime.fromtimestamp(
        (
            timestamp + timedelta(minutes=5)
        ).timestamp(),
        timezone.utc,
    )


@pytest.mark.parametrize(
    "scenario",
    [
        "before_model",
        "tools_pending",
        "tool_results_committed",
    ],
)
def test_safe_takeover_preserves_execution(
    tmp_path,
    monkeypatch,
    scenario,
):
    path = tmp_path / "takeover.db"

    with SQLiteStore(path) as store, SQLiteStore(path) as other:
        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
            scenario=scenario,
        )

        approval = make_takeover_approval(
            run,
            checkpoint,
        )

        lease = freeze_takeover_clock(
            monkeypatch,
            run,
        )

        resumed, saved = store.takeover_run(
            run.run_id,
            approval,
            lease,
            allow_sensitive=True,
            **current,
        )

        assert resumed.owner_id == approval.new_owner_id
        assert resumed.owner_epoch == run.owner_epoch + 1
        assert resumed.version == run.version + 3
        assert resumed.status == RunStatus.RUNNING
        assert resumed.lease_until == lease

        assert resumed.max_steps == run.max_steps

        assert (
            resumed.attempted_model_rounds
            == run.attempted_model_rounds
        )

        assert (
            resumed.completed_model_rounds
            == run.completed_model_rounds
        )

        assert (
            resumed.committed_tool_results
            == run.committed_tool_results
        )

        assert saved.run_version == resumed.version
        assert saved.run_status == resumed.status
        assert saved.checkpoint_id != checkpoint.checkpoint_id

        excluded = {
            "checkpoint_id",
            "created_at",
            "through_seq",
            "checkpoint_sequence",
            "run_version",
            "checksum",
        }

        assert saved.model_dump(
            exclude=excluded
        ) == checkpoint.model_dump(
            exclude=excluded
        )

        assert other.get_run(run.run_id) == resumed

        assert other.latest_checkpoint(
            run.run_id
        ) == saved

        assert other.get_checkpoint(
            checkpoint.checkpoint_id
        ) == checkpoint

        events = other.list_events(
            run.run_id,
            limit=1000,
        )

        assert [
            event.event_type
            for event in events[-4:]
        ] == [
            EventType.RUN_INTERRUPTED,
            EventType.CHECKPOINT_CREATED,
            EventType.RUN_RESUMED,
            EventType.CHECKPOINT_CREATED,
        ]

        # stale owner cannot obtain a valid execution fence
        with pytest.raises(OwnershipConflict):
            other.check_run_fence(
                resumed.run_id,
                resumed.version,
                run.owner_id,
                run.owner_epoch,
            )

        # stale owner cannot append execution events
        with pytest.raises(OwnershipConflict):
            other.append_event(
                ExecutionEvent(
                    run_id=resumed.run_id,
                    seq=1,
                    event_type=EventType.MODEL_STARTED,
                    round_number=1,
                ),
                run.owner_id,
                run.owner_epoch,
            )

        assert other.check_run_fence(
            resumed.run_id,
            resumed.version,
            resumed.owner_id,
            resumed.owner_epoch,
        ) == resumed

        # old approval cannot be reused by another connection
        with pytest.raises(InvalidRecoveryState):
            other.takeover_run(
                run.run_id,
                approval,
                lease,
                allow_sensitive=True,
                **current,
            )

        # the new checkpoint remains recoverable
        plan = inspect_recovery_plan(
            other,
            run.run_id,
            **current,
        )

        assert plan.remaining_rounds == (
            run.max_steps - run.attempted_model_rounds
        )

        assert not plan.execution_authorized


def test_safe_takeover_interrupted_run(
    tmp_path,
    monkeypatch,
):
    with SQLiteStore(tmp_path / "takeover.db") as store:
        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
        )

        target = transition_run(
            run,
            RunStatus.INTERRUPTED,
        )

        draft = checkpoint.model_copy(
            deep=True,
            update={
                "checkpoint_id": uuid4(),
                "checksum": None,
                "run_version": target.version,
                "run_status": target.status,
            },
        )

        checkpoint = store.save_checkpoint(
            draft,
            run.version,
            run.owner_id,
            run.owner_epoch,
            run=target,
            event=ExecutionEvent(
                run_id=run.run_id,
                seq=1,
                event_type=EventType.RUN_INTERRUPTED,
            ),
            allow_sensitive=True,
        )

        interrupted = store.get_run(run.run_id)

        approval = make_takeover_approval(
            interrupted,
            checkpoint,
        )

        lease = freeze_takeover_clock(
            monkeypatch,
            interrupted,
        )

        resumed, saved = store.takeover_run(
            interrupted.run_id,
            approval,
            lease,
            allow_sensitive=True,
            **current,
        )

        assert resumed.status == RunStatus.RUNNING

        assert (
            resumed.version
            == interrupted.version + 2
        )

        assert (
            resumed.owner_epoch
            == interrupted.owner_epoch + 1
        )

        assert saved.run_version == resumed.version

        assert (
            saved.through_seq
            == checkpoint.through_seq + 2
        )


@pytest.mark.parametrize(
    ("scenario", "expired", "max_steps", "reason"),
    [
        (
            "before_model",
            False,
            8,
            "active_lease",
        ),
        (
            "model_in_flight",
            True,
            8,
            "unknown_model_outcome",
        ),
        (
            "tool_in_flight",
            True,
            8,
            "unsupported takeover run status",
        ),
        (
            "tools_pending",
            True,
            1,
            "model_budget_exhausted",
        ),
    ],
)
def test_safe_takeover_rejects_blocked_state(
    tmp_path,
    monkeypatch,
    scenario,
    expired,
    max_steps,
    reason,
):
    with SQLiteStore(tmp_path / "takeover.db") as store:
        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
            scenario=scenario,
            max_steps=max_steps,
        )

        approval = make_takeover_approval(
            run,
            checkpoint,
        )

        lease = (
            freeze_takeover_clock(monkeypatch, run)
            if expired
            else run.lease_until + timedelta(minutes=5)
        )

        with pytest.raises(
            InvalidRecoveryState,
            match=reason,
        ):
            store.takeover_run(
                run.run_id,
                approval,
                lease,
                allow_sensitive=True,
                **current,
            )

        assert store.get_run(run.run_id) == run

        assert store.latest_checkpoint(
            run.run_id
        ) == checkpoint


@pytest.mark.parametrize(
    "field",
    [
        "run_version",
        "previous_owner_id",
        "previous_owner_epoch",
        "checkpoint_id",
        "through_seq",
    ],
)
def test_safe_takeover_rejects_stale_approval(
    tmp_path,
    monkeypatch,
    field,
):
    with SQLiteStore(tmp_path / "takeover.db") as store:
        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
        )

        approval = make_takeover_approval(
            run,
            checkpoint,
        )

        value = getattr(approval, field)

        changed = (
            value + 1
            if type(value) is int
            else uuid4()
        )

        approval = replace(
            approval,
            **{field: changed},
        )

        lease = freeze_takeover_clock(
            monkeypatch,
            run,
        )

        with pytest.raises(
            InvalidRecoveryState,
            match="approval does not match",
        ):
            store.takeover_run(
                run.run_id,
                approval,
                lease,
                allow_sensitive=True,
                **current,
            )

        assert store.get_run(run.run_id) == run


def test_safe_takeover_rejects_expired_approval(
    tmp_path,
    monkeypatch,
):
    with SQLiteStore(tmp_path / "takeover.db") as store:
        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
        )

        approval = replace(
            make_takeover_approval(run, checkpoint),
            approved_until=run.lease_until,
        )

        lease = freeze_takeover_clock(
            monkeypatch,
            run,
        )

        with pytest.raises(
            InvalidRecoveryState,
            match="approval has expired",
        ):
            store.takeover_run(
                run.run_id,
                approval,
                lease,
                allow_sensitive=True,
                **current,
            )

        assert store.get_run(run.run_id) == run


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (
            "config",
            "execution configuration has changed",
        ),
        (
            "workspace",
            "workspace fingerprint mismatch",
        ),
    ],
)
def test_safe_takeover_revalidates_environment(
    tmp_path,
    monkeypatch,
    change,
    reason,
):
    with SQLiteStore(tmp_path / "takeover.db") as store:
        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
        )

        approval = make_takeover_approval(
            run,
            checkpoint,
        )

        lease = freeze_takeover_clock(
            monkeypatch,
            run,
        )

        if change == "config":
            current["current_config"] = (
                run.execution_config.model_copy(
                    update={"model": "changed-model"}
                )
            )

        else:
            (current["workspace"] / "main.py").write_text(
                "value = 999\n",
                encoding="utf-8",
            )

        with pytest.raises(
            InvalidRecoveryState,
            match=reason,
        ):
            store.takeover_run(
                run.run_id,
                approval,
                lease,
                allow_sensitive=True,
                **current,
            )

        assert store.get_run(run.run_id) == run


def test_safe_takeover_requires_persistence_consent(
    tmp_path,
    monkeypatch,
):
    with SQLiteStore(tmp_path / "takeover.db") as store:
        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
        )

        approval = make_takeover_approval(
            run,
            checkpoint,
        )

        lease = freeze_takeover_clock(
            monkeypatch,
            run,
        )

        with pytest.raises(
            IntegrityViolation,
            match="authorization required",
        ):
            store.takeover_run(
                run.run_id,
                approval,
                lease,
                **current,
            )

        assert store.get_run(run.run_id) == run


def test_safe_takeover_rolls_back_on_failure(
    tmp_path,
    monkeypatch,
):
    path = tmp_path / "takeover.db"

    with SQLiteStore(path) as store, SQLiteStore(path) as other:
        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
            scenario="tool_results_committed",
        )

        original_events = store.list_events(
            run.run_id,
            limit=1000,
        )

        approval = make_takeover_approval(
            run,
            checkpoint,
        )

        lease = freeze_takeover_clock(
            monkeypatch,
            run,
        )

        original_save = store.save_checkpoint
        calls = 0

        def failing_save(*args, **kwargs):
            nonlocal calls

            saved = original_save(
                *args,
                **kwargs,
            )

            calls += 1

            # fail after writing the resumed checkpoint
            if calls == 2:
                raise IntegrityViolation(
                    "synthetic takeover failure"
                )

            return saved

        monkeypatch.setattr(
            store,
            "save_checkpoint",
            failing_save,
        )

        with pytest.raises(
            IntegrityViolation,
            match="synthetic takeover failure",
        ):
            store.takeover_run(
                run.run_id,
                approval,
                lease,
                allow_sensitive=True,
                **current,
            )

        assert calls == 2

        # verify the entire transaction was rolled back
        assert other.get_run(run.run_id) == run

        assert other.latest_checkpoint(
            run.run_id
        ) == checkpoint

        assert other.list_events(
            run.run_id,
            limit=1000,
        ) == original_events

_CRASH_TAKEOVER_SCRIPT = """
import os
import sys
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from devagent.memory.recovery_takeover import TakeoverApproval
from devagent.memory.sqlite_store import SQLiteStore
import devagent.memory.sqlite_store as sqlite_module


path = sys.argv[1]
run_id = UUID(sys.argv[2])
boundary = sys.argv[3]
new_owner = UUID(sys.argv[4])

with SQLiteStore(path) as store:
    run = store.get_run(run_id)
    checkpoint = store.latest_checkpoint(run_id)

    # simulate an expired lease
    timestamp = run.lease_until + timedelta(seconds=1)

    class FutureDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(
                timestamp.timestamp(),
                tz or timezone.utc,
            )

    sqlite_module.datetime = FutureDatetime

    approval = TakeoverApproval(
        run_id=run.run_id,
        run_version=run.version,
        previous_owner_id=run.owner_id,
        previous_owner_epoch=run.owner_epoch,
        checkpoint_id=checkpoint.checkpoint_id,
        through_seq=checkpoint.through_seq,
        new_owner_id=new_owner,
        approved_until=timestamp + timedelta(minutes=2),
        executor_quiescence="synthetic executor check",
        external_operations_quiescence="synthetic operation check",
        uncertain_side_effects="synthetic side effect check",
    )

    lease_until = FutureDatetime.fromtimestamp(
        (timestamp + timedelta(minutes=5)).timestamp(),
        timezone.utc,
    )

    def takeover():
        return store.takeover_run(
            run_id,
            approval,
            lease_until,
            current_config=run.execution_config,
            current_max_steps=run.max_steps,
            workspace=run.workspace,
            current_system_prompt=(
                checkpoint.original_system_prompt
            ),
            allow_sensitive=True,
        )

    if boundary == "before_commit":
        with store.transaction():
            resumed, saved = takeover()

            assert resumed.owner_id == new_owner
            assert saved.run_version == resumed.version

            print("takeover written but not committed", flush=True)

            # terminate without rollback or cleanup
            os._exit(71)

    elif boundary == "after_commit":
        resumed, saved = takeover()

        assert resumed.owner_id == new_owner
        assert saved.run_version == resumed.version

        print("takeover committed", flush=True)

        # terminate without closing the database
        os._exit(72)

    else:
        raise ValueError("invalid crash boundary")
"""


@pytest.mark.parametrize(
    "scenario",
    [
        "before_model",
        "tools_pending",
        "tool_results_committed",
    ],
)
@pytest.mark.parametrize(
    "boundary",
    [
        "before_commit",
        "after_commit",
    ],
)
def test_process_crash_recovery(
    tmp_path,
    scenario,
    boundary,
):
    path = tmp_path / "crash-recovery.db"
    new_owner = uuid4()

    # persist the original execution state
    with SQLiteStore(path) as store:
        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
            scenario=scenario,
        )

        original_events = store.list_events(
            run.run_id,
            limit=1000,
        )

        original_checkpoints = store.list_checkpoints(
            run.run_id,
            limit=100,
        )

    # execute takeover in an independent process
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            _CRASH_TAKEOVER_SCRIPT,
            str(path),
            str(run.run_id),
            boundary,
            str(new_owner),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    expected_code = (
        71
        if boundary == "before_commit"
        else 72
    )

    expected_message = (
        "takeover written but not committed"
        if boundary == "before_commit"
        else "takeover committed"
    )

    # ensure the process reached the intended crash point
    assert process.returncode == expected_code, (
        process.stdout,
        process.stderr,
    )

    assert expected_message in process.stdout

    # reopen the database without relying on child cleanup
    with SQLiteStore(path) as store:
        recovered = store.get_run(run.run_id)

        latest_checkpoint = store.latest_checkpoint(
            run.run_id
        )

        recovered_events = store.list_events(
            run.run_id,
            limit=1000,
        )

        recovered_checkpoints = store.list_checkpoints(
            run.run_id,
            limit=100,
        )

        if boundary == "before_commit":
            # uncommitted changes must disappear
            assert recovered == run
            assert latest_checkpoint == checkpoint
            assert recovered_events == original_events

            assert (
                recovered_checkpoints
                == original_checkpoints
            )

            assert store.check_run_fence(
                run.run_id,
                run.version,
                run.owner_id,
                run.owner_epoch,
            ) == run

            with pytest.raises(OwnershipConflict):
                store.check_run_fence(
                    run.run_id,
                    run.version,
                    new_owner,
                    run.owner_epoch + 1,
                )

        else:
            # committed changes must survive process termination
            assert recovered.owner_id == new_owner

            assert (
                recovered.owner_epoch
                == run.owner_epoch + 1
            )

            assert recovered.version == run.version + 3

            assert recovered.status == RunStatus.RUNNING

            assert latest_checkpoint.run_version == (
                recovered.version
            )

            assert latest_checkpoint.through_seq == (
                checkpoint.through_seq + 4
            )

            assert (
                recovered_events[:len(original_events)]
                == original_events
            )

            assert [
                event.event_type
                for event in recovered_events[-4:]
            ] == [
                EventType.RUN_INTERRUPTED,
                EventType.CHECKPOINT_CREATED,
                EventType.RUN_RESUMED,
                EventType.CHECKPOINT_CREATED,
            ]

            assert len(recovered_checkpoints) == (
                len(original_checkpoints) + 2
            )

            assert (
                recovered_checkpoints[:len(original_checkpoints)]
                == original_checkpoints
            )

            with pytest.raises(OwnershipConflict):
                store.check_run_fence(
                    recovered.run_id,
                    recovered.version,
                    run.owner_id,
                    run.owner_epoch,
                )

            assert store.check_run_fence(
                recovered.run_id,
                recovered.version,
                new_owner,
                recovered.owner_epoch,
            ) == recovered

        # execution progress must survive either crash boundary
        for field in (
            "attempted_model_rounds",
            "completed_model_rounds",
            "committed_tool_results",
            "max_steps",
        ):
            assert (
                getattr(recovered, field)
                == getattr(run, field)
            )

        assert (
            latest_checkpoint.raw_history
            == checkpoint.raw_history
        )

        assert (
            latest_checkpoint.round_metrics
            == checkpoint.round_metrics
        )

        # verify the complete recovered execution state
        plan = inspect_recovery_plan(
            store,
            run.run_id,
            page_size=1,
            **current,
        )

        expected_action = {
            "before_model": NextAction.CALL_MODEL,
            "tools_pending": (
                NextAction.EXECUTE_PENDING_TOOLS
            ),
            "tool_results_committed": (
                NextAction.CALL_MODEL
            ),
        }[scenario]

        assert plan.next_action == expected_action

        assert plan.remaining_rounds == (
            run.max_steps
            - run.attempted_model_rounds
        )

        assert not plan.execution_authorized

        assert store.get_checkpoint(
            checkpoint.checkpoint_id
        ) == checkpoint

import json
import math
import statistics
import subprocess
import sys

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier
from time import perf_counter_ns


# process crash recovery


_PHASE46_CRASH_SCRIPT = """
import os
import sys

from datetime import datetime, timedelta, timezone
from uuid import UUID

from devagent.memory.recovery_takeover import TakeoverApproval
from devagent.memory.sqlite_store import SQLiteStore
import devagent.memory.sqlite_store as sqlite_module


path = sys.argv[1]
run_id = UUID(sys.argv[2])
new_owner = UUID(sys.argv[3])
boundary = sys.argv[4]


with SQLiteStore(path) as store:
    run = store.get_run(run_id)
    checkpoint = store.latest_checkpoint(run_id)

    timestamp = run.lease_until + timedelta(seconds=1)

    class FutureDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(
                timestamp.timestamp(),
                tz or timezone.utc,
            )

    sqlite_module.datetime = FutureDatetime

    approval = TakeoverApproval(
        run_id=run.run_id,
        run_version=run.version,
        previous_owner_id=run.owner_id,
        previous_owner_epoch=run.owner_epoch,
        checkpoint_id=checkpoint.checkpoint_id,
        through_seq=checkpoint.through_seq,
        new_owner_id=new_owner,
        approved_until=timestamp + timedelta(minutes=2),
        executor_quiescence="synthetic executor check",
        external_operations_quiescence="synthetic operation check",
        uncertain_side_effects="synthetic side effect check",
    )

    lease = FutureDatetime.fromtimestamp(
        (timestamp + timedelta(minutes=5)).timestamp(),
        timezone.utc,
    )

    original_save = store.save_checkpoint

    if boundary == "after_first_checkpoint":

        def crash_after_save(*args, **kwargs):
            original_save(*args, **kwargs)

            print(
                "first checkpoint written",
                flush=True,
            )

            os._exit(73)

        store.save_checkpoint = crash_after_save

    resumed, saved = store.takeover_run(
        run_id,
        approval,
        lease,
        current_config=run.execution_config,
        current_max_steps=run.max_steps,
        workspace=run.workspace,
        current_system_prompt=(
            checkpoint.original_system_prompt
        ),
        allow_sensitive=True,
    )

    assert resumed.owner_id == new_owner
    assert saved.run_version == resumed.version

    if boundary == "after_commit":
        print("takeover committed", flush=True)
        os._exit(74)

    raise AssertionError("unexpected crash boundary")
"""


@pytest.mark.parametrize(
    "boundary",
    [
        "after_first_checkpoint",
        "after_commit",
    ],
)
def test_phase46_process_crash(
    tmp_path,
    boundary,
):
    path = tmp_path / "crash.db"
    new_owner = uuid4()

    with SQLiteStore(path) as store:
        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
            scenario="tool_results_committed",
        )

        events_before = store.list_events(
            run.run_id,
            limit=1000,
        )

        checkpoints_before = store.list_checkpoints(
            run.run_id,
            limit=100,
        )

    process = subprocess.run(
        [
            sys.executable,
            "-c",
            _PHASE46_CRASH_SCRIPT,
            str(path),
            str(run.run_id),
            str(new_owner),
            boundary,
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    expected_code = (
        73
        if boundary == "after_first_checkpoint"
        else 74
    )

    expected_message = (
        "first checkpoint written"
        if boundary == "after_first_checkpoint"
        else "takeover committed"
    )

    assert process.returncode == expected_code, (
        process.stdout,
        process.stderr,
    )

    assert expected_message in process.stdout

    with SQLiteStore(path) as store:
        recovered = store.get_run(run.run_id)

        saved = store.latest_checkpoint(
            run.run_id
        )

        events = store.list_events(
            run.run_id,
            limit=1000,
        )

        checkpoints = store.list_checkpoints(
            run.run_id,
            limit=100,
        )

        if boundary == "after_first_checkpoint":
            assert recovered == run
            assert saved == checkpoint
            assert events == events_before
            assert checkpoints == checkpoints_before

        else:
            assert recovered.owner_id == new_owner

            assert (
                recovered.owner_epoch
                == run.owner_epoch + 1
            )

            assert (
                recovered.version
                == run.version + 3
            )

            assert recovered.status == RunStatus.RUNNING

            assert saved.run_version == recovered.version

            assert events[:len(events_before)] == (
                events_before
            )

            assert [
                event.event_type
                for event in events[-4:]
            ] == [
                EventType.RUN_INTERRUPTED,
                EventType.CHECKPOINT_CREATED,
                EventType.RUN_RESUMED,
                EventType.CHECKPOINT_CREATED,
            ]

            assert len(checkpoints) == (
                len(checkpoints_before) + 2
            )

            assert checkpoints[:len(checkpoints_before)] == (
                checkpoints_before
            )

            with pytest.raises(OwnershipConflict):
                store.check_run_fence(
                    recovered.run_id,
                    recovered.version,
                    run.owner_id,
                    run.owner_epoch,
                )

        # verify execution progress remains unchanged
        for field in (
            "attempted_model_rounds",
            "completed_model_rounds",
            "committed_tool_results",
            "max_steps",
        ):
            assert getattr(recovered, field) == (
                getattr(run, field)
            )

        assert saved.raw_history == checkpoint.raw_history

        assert (
            saved.round_metrics
            == checkpoint.round_metrics
        )

        plan = inspect_recovery_plan(
            store,
            run.run_id,
            **current,
        )

        assert plan.next_action == NextAction.CALL_MODEL

        assert plan.remaining_rounds == (
            run.max_steps
            - run.attempted_model_rounds
        )

        assert not plan.execution_authorized


# concurrent takeover


def test_phase46_concurrent_takeover(
    tmp_path,
    monkeypatch,
):
    path = tmp_path / "concurrent.db"

    with SQLiteStore(path) as store:
        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
            scenario="tool_results_committed",
        )

        events_before = store.list_events(
            run.run_id,
            limit=1000,
        )

    approval_one = make_takeover_approval(
        run,
        checkpoint,
    )

    approval_two = replace(
        approval_one,
        new_owner_id=uuid4(),
    )

    lease = freeze_takeover_clock(
        monkeypatch,
        run,
    )

    barrier = Barrier(2)

    def compete(approval):
        # each worker uses an independent connection
        with SQLiteStore(
            path,
            busy_timeout_ms=10000,
        ) as store:

            barrier.wait(timeout=15)

            try:
                resumed, saved = store.takeover_run(
                    run.run_id,
                    approval,
                    lease,
                    allow_sensitive=True,
                    **current,
                )

                return (
                    "won",
                    resumed.owner_id,
                )

            except InvalidRecoveryState:
                return (
                    "rejected",
                    approval.new_owner_id,
                )

    with ThreadPoolExecutor(
        max_workers=2
    ) as executor:

        futures = [
            executor.submit(
                compete,
                approval,
            )
            for approval in (
                approval_one,
                approval_two,
            )
        ]

        outcomes = [
            future.result(timeout=30)
            for future in futures
        ]

    winners = [
        owner
        for outcome, owner in outcomes
        if outcome == "won"
    ]

    rejected = [
        owner
        for outcome, owner in outcomes
        if outcome == "rejected"
    ]

    assert len(winners) == 1
    assert len(rejected) == 1

    with SQLiteStore(path) as store:
        recovered = store.get_run(
            run.run_id
        )

        saved = store.latest_checkpoint(
            run.run_id
        )

        events = store.list_events(
            run.run_id,
            limit=1000,
        )

        assert recovered.owner_id == winners[0]

        assert (
            recovered.owner_epoch
            == run.owner_epoch + 1
        )

        assert (
            recovered.version
            == run.version + 3
        )

        assert saved.run_version == recovered.version

        # only one takeover must be committed
        assert len(events) == (
            len(events_before) + 4
        )

        for invalid_owner, epoch in (
            (run.owner_id, run.owner_epoch),
            (rejected[0], recovered.owner_epoch),
        ):
            with pytest.raises(OwnershipConflict):
                store.check_run_fence(
                    recovered.run_id,
                    recovered.version,
                    invalid_owner,
                    epoch,
                )

        assert store.check_run_fence(
            recovered.run_id,
            recovered.version,
            winners[0],
            recovered.owner_epoch,
        ) == recovered


# approval and recovery safety


def test_phase46_approval_expires_during_validation(
    tmp_path,
    monkeypatch,
):
    from devagent.memory import recovery_takeover

    with SQLiteStore(
        tmp_path / "approval.db"
    ) as store:

        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
        )

        approval = make_takeover_approval(
            run,
            checkpoint,
        )

        lease = freeze_takeover_clock(
            monkeypatch,
            run,
        )

        events_before = store.list_events(
            run.run_id,
            limit=1000,
        )

        original_validate = (
            recovery_takeover.validate_takeover_candidate
        )

        def expire_after_validation(*args, **kwargs):
            result = original_validate(
                *args,
                **kwargs,
            )

            timestamp = (
                approval.approved_until
                + timedelta(seconds=1)
            )

            class ExpiredDatetime(datetime):
                @classmethod
                def now(cls, tz=None):
                    return cls.fromtimestamp(
                        timestamp.timestamp(),
                        tz or timezone.utc,
                    )

            monkeypatch.setattr(
                "devagent.memory.sqlite_store.datetime",
                ExpiredDatetime,
            )

            return result

        monkeypatch.setattr(
            recovery_takeover,
            "validate_takeover_candidate",
            expire_after_validation,
        )

        with pytest.raises(
            InvalidRecoveryState,
            match="approval has expired",
        ):
            store.takeover_run(
                run.run_id,
                approval,
                lease,
                allow_sensitive=True,
                **current,
            )

        assert store.get_run(run.run_id) == run

        assert store.latest_checkpoint(
            run.run_id
        ) == checkpoint

        assert store.list_events(
            run.run_id,
            limit=1000,
        ) == events_before


@pytest.mark.parametrize(
    "problem",
    [
        "same_owner",
        "invalid_epoch",
        "invalid_sequence",
        "missing_evidence",
        "naive_expiry",
    ],
)
def test_phase46_invalid_takeover_approval(
    tmp_path,
    problem,
):
    with SQLiteStore(
        tmp_path / "approval.db"
    ) as store:

        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
        )

        approval = make_takeover_approval(
            run,
            checkpoint,
        )

        changes = {
            "same_owner": {
                "new_owner_id": run.owner_id,
            },
            "invalid_epoch": {
                "previous_owner_epoch": 0,
            },
            "invalid_sequence": {
                "through_seq": 0,
            },
            "missing_evidence": {
                "executor_quiescence": " ",
            },
            "naive_expiry": {
                "approved_until": (
                    approval.approved_until.replace(
                        tzinfo=None
                    )
                ),
            },
        }[problem]

        with pytest.raises(ValueError):
            replace(
                approval,
                **changes,
            )

        assert store.get_run(run.run_id) == run


def test_phase46_terminal_run_recovery(
    tmp_path,
    monkeypatch,
):
    with SQLiteStore(
        tmp_path / "terminal.db"
    ) as store:

        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
        )

        target = transition_run(
            run,
            RunStatus.FAILED,
        )

        draft = checkpoint.model_copy(
            deep=True,
            update={
                "checkpoint_id": uuid4(),
                "checksum": None,
                "run_version": target.version,
                "run_status": target.status,
            },
        )

        saved = store.save_checkpoint(
            draft,
            run.version,
            run.owner_id,
            run.owner_epoch,
            run=target,
            event=ExecutionEvent(
                run_id=run.run_id,
                seq=1,
                event_type=EventType.RUN_FAILED,
            ),
            allow_sensitive=True,
        )

        failed = store.get_run(
            run.run_id
        )

        expire_lease(
            monkeypatch,
            failed,
        )

        plan = inspect_recovery_plan(
            store,
            failed.run_id,
            **current,
        )

        assert plan.next_action == NextAction.NONE

        assert (
            RecoveryBlocker.TERMINAL_RUN
            in plan.blockers
        )

        assert not plan.takeover_candidate
        assert not plan.execution_authorized

        approval = make_takeover_approval(
            failed,
            saved,
        )

        lease = freeze_takeover_clock(
            monkeypatch,
            failed,
        )

        with pytest.raises(
            InvalidRecoveryState,
            match="unsupported takeover run status",
        ):
            store.takeover_run(
                failed.run_id,
                approval,
                lease,
                allow_sensitive=True,
                **current,
            )

        assert store.get_run(
            failed.run_id
        ) == failed


def test_phase46_approval_rejects_later_event(
    tmp_path,
    monkeypatch,
):
    with SQLiteStore(
        tmp_path / "stale.db"
    ) as store:

        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
        )

        approval = make_takeover_approval(
            run,
            checkpoint,
        )

        # advance event history after approval creation
        store.append_event(
            ExecutionEvent(
                run_id=run.run_id,
                seq=1,
                event_type=EventType.MODEL_STARTED,
                round_number=1,
            ),
            run.owner_id,
            run.owner_epoch,
        )

        events_before = store.list_events(
            run.run_id,
            limit=1000,
        )

        lease = freeze_takeover_clock(
            monkeypatch,
            run,
        )

        with pytest.raises(
            InvalidRecoveryState,
            match="current checkpoint",
        ):
            store.takeover_run(
                run.run_id,
                approval,
                lease,
                allow_sensitive=True,
                **current,
            )

        assert store.get_run(run.run_id) == run

        assert store.latest_checkpoint(
            run.run_id
        ) == checkpoint

        assert store.list_events(
            run.run_id,
            limit=1000,
        ) == events_before


def test_phase46_failed_tool_blocks_takeover(
    tmp_path,
    monkeypatch,
):
    with SQLiteStore(
        tmp_path / "failed-tool.db"
    ) as store:

        run, checkpoint, current = make_plan_case(
            store,
            tmp_path,
            scenario="tool_in_flight",
        )

        result = {
            "role": "tool",
            "tool_call_id": (
                checkpoint.in_flight_tool_call_id
            ),
            "content": (
                '{"ok":false,"error":"synthetic failure"}'
            ),
        }

        target = transition_run(
            run,
            RunStatus.RUNNING,
        ).model_copy(
            update={
                "committed_tool_results": (
                    run.committed_tool_results + 1
                ),
            }
        )

        draft = checkpoint.model_copy(
            deep=True,
            update={
                "checkpoint_id": uuid4(),
                "checksum": None,
                "run_version": target.version,
                "run_status": target.status,
                "execution_cursor": (
                    "tool_results_committed"
                ),
                "raw_history": [
                    *checkpoint.raw_history,
                    result,
                ],
                "committed_tool_results": [
                    *checkpoint.committed_tool_results,
                    result,
                ],
                "committed_tool_count": (
                    target.committed_tool_results
                ),
                "in_flight_operation_id": None,
                "in_flight_tool_call_id": None,
            },
        )

        saved = store.save_checkpoint(
            draft,
            run.version,
            run.owner_id,
            run.owner_epoch,
            run=target,
            event=ExecutionEvent(
                run_id=run.run_id,
                seq=1,
                event_type=EventType.TOOL_FAILED,
                operation_id=(
                    checkpoint.in_flight_operation_id
                ),
                round_number=checkpoint.current_round,
                tool_call_id=(
                    checkpoint.in_flight_tool_call_id
                ),
                payload={
                    "outcome": "error",
                    "error_type": "SyntheticError",
                },
            ),
            allow_sensitive=True,
        )

        current_run = store.get_run(
            run.run_id
        )

        expire_lease(
            monkeypatch,
            current_run,
        )

        plan = inspect_recovery_plan(
            store,
            run.run_id,
            **current,
        )

        assert len(plan.tool_report.failed_tools) == 1

        assert (
            RecoveryBlocker.FAILED_TOOL_REVIEW
            in plan.blockers
        )

        assert not plan.takeover_candidate
        assert not plan.execution_authorized

        approval = make_takeover_approval(
            current_run,
            saved,
        )

        lease = freeze_takeover_clock(
            monkeypatch,
            current_run,
        )

        with pytest.raises(
            InvalidRecoveryState,
            match="failed_tool_review",
        ):
            store.takeover_run(
                run.run_id,
                approval,
                lease,
                allow_sensitive=True,
                **current,
            )

        assert store.get_run(
            run.run_id
        ) == current_run


# recovery performance benchmark


def test_phase46_recovery_benchmark(
    tmp_path,
):
    scenarios = [
        "before_model",
        "model_in_flight",
        "tools_pending",
        "tool_in_flight",
        "tool_results_committed",
    ]

    repeats = 10
    results = []

    expected_actions = {
        "before_model": NextAction.CALL_MODEL,
        "model_in_flight": NextAction.NONE,
        "tools_pending": (
            NextAction.EXECUTE_PENDING_TOOLS
        ),
        "tool_in_flight": NextAction.NONE,
        "tool_results_committed": (
            NextAction.CALL_MODEL
        ),
    }

    for scenario in scenarios:

        root = tmp_path / scenario
        root.mkdir()

        path = root / "benchmark.db"

        # create and persist the synthetic workload
        with SQLiteStore(path) as store:
            run, checkpoint, current = make_plan_case(
                store,
                root,
                scenario=scenario,
            )

        samples = []

        with SQLiteStore(path) as store:

            events = store.list_events(
                run.run_id,
                limit=1000,
            )

            checkpoints = store.list_checkpoints(
                run.run_id,
                limit=100,
            )

            # warm up the recovery path
            inspect_recovery_plan(
                store,
                run.run_id,
                **current,
            )

            for _ in range(repeats):

                started = perf_counter_ns()

                plan = inspect_recovery_plan(
                    store,
                    run.run_id,
                    **current,
                )

                elapsed_ms = (
                    perf_counter_ns() - started
                ) / 1_000_000

                assert plan.next_action == (
                    expected_actions[scenario]
                )

                assert plan.remaining_rounds == (
                    run.max_steps
                    - run.attempted_model_rounds
                )

                assert not plan.execution_authorized

                samples.append(elapsed_ms)

            # verify benchmark inspection has no side effects
            assert store.get_run(
                run.run_id
            ) == run

            assert store.latest_checkpoint(
                run.run_id
            ) == checkpoint

            assert store.list_events(
                run.run_id,
                limit=1000,
            ) == events

        ordered = sorted(samples)

        p95_index = (
            math.ceil(0.95 * len(ordered)) - 1
        )

        # measure retained database size after normal close
        database_bytes = path.stat().st_size

        wal_path = path.with_name(
            path.name + "-wal"
        )

        if wal_path.exists():
            database_bytes += (
                wal_path.stat().st_size
            )

        results.append({
            "scenario": scenario,
            "samples": repeats,
            "correct_inspections": len(samples),
            "mean_ms": round(
                statistics.mean(samples),
                3,
            ),
            "p50_ms": round(
                statistics.median(samples),
                3,
            ),
            "p95_ms": round(
                ordered[p95_index],
                3,
            ),
            "max_ms": round(
                max(samples),
                3,
            ),
            "event_count": len(events),
            "checkpoint_count": len(checkpoints),
            "database_bytes": database_bytes,
        })

    summary = {
        "scenario_count": len(scenarios),
        "total_inspections": (
            len(scenarios) * repeats
        ),
        "correct_inspections": sum(
            result["correct_inspections"]
            for result in results
        ),
        "results": results,
    }

    print(
        "\nRECOVERY_BENCHMARK\n"
        + json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    assert summary["correct_inspections"] == (
        summary["total_inspections"]
    )