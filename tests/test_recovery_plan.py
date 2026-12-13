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