"""Checkpoint store behavior with synthetic state and temporary databases."""
from datetime import datetime, timedelta, timezone
import sqlite3
from uuid import UUID, uuid4

import pytest
from devagent.memory.recovery import InvalidRecoveryState
from devagent.memory.recovery_history import (
    CheckpointHistoryStatus,
    inspect_checkpoint_history,
)
from devagent.memory.checkpoint import CheckpointTooLarge, MAX_CHECKPOINT_BYTES, configuration_fingerprint
from devagent.memory.models import Checkpoint, EventType, ExecutionEvent, Run, RunStatus, Session
from devagent.memory.sqlite_store import SQLiteStore
from devagent.memory.store import VersionConflict
from devagent.memory.store import CorruptedRecord, DuplicateRecord, IntegrityViolation, OwnershipConflict, RecordNotFound
from devagent.runtime.state import transition_run
from devagent.memory.recovery_rounds import (
    recover_model_round_budget,
)
from devagent.memory.recovery_model import (
    recover_model_operations,
)
from devagent.memory.recovery import (
    InvalidRecoveryState,
    RecoveryAction,
)
from devagent.memory.recovery_history import (
    CheckpointHistoryStatus,
    inspect_checkpoint_history,
)
from devagent.memory.recovery_model import (
    recover_model_operations,
)
from devagent.memory.recovery_tools import (
    recover_tool_operations,
)

def event(run, kind, **kw):
    return ExecutionEvent(run_id=run.run_id, seq=1, event_type=kind, **kw)


def running(store):
    session = Session()
    store.create_session(session)
    run = Run(session_id=session.session_id, task="synthetic task", workspace="workspace")
    store.create_run_with_event(run, event(run, EventType.RUN_CREATED))
    owner = uuid4()
    owned = store.acquire_run(run.run_id, 0, owner, datetime.now(timezone.utc) + timedelta(minutes=3))
    started, _ = store.transition_run_with_event(transition_run(owned, RunStatus.RUNNING), owned.version,
                                                  owner, owned.owner_epoch, event(owned, EventType.RUN_STARTED))
    return started, owner


def draft(run):
    config = run.execution_config
    manifest = dict(provider=config.provider, model=config.model, retrieval=config.retrieval,
                    max_steps=run.max_steps, token_budget=config.token_budget,
                    workspace_identifier=run.workspace, system_prompt_digest=None,
                    skill_digest=None, tool_schema_digest=None, embedding_model=None,
                    reserved_output_tokens=config.reserved_output_tokens)
    return Checkpoint(run_id=run.run_id, through_seq=1, checkpoint_sequence=1, current_round=0,
                      execution_cursor="before_model", configuration_fingerprint=configuration_fingerprint(**manifest),
                      fingerprint_manifest=manifest, workspace_fingerprint=None, run_version=run.version,
                      attempted_model_rounds=0, completed_model_rounds=0, committed_tool_count=0,
                      max_steps=run.max_steps, original_task=run.task, original_system_prompt="system",
                      raw_history=[{"role": "system", "content": "system"},
                                   {"role": "user", "content": run.task}])


def save(store, run, owner, cp=None):
    return store.save_checkpoint(cp or draft(run), run.version, owner, run.owner_epoch, allow_sensitive=True)


def test_pagination_and_independent_run_sequences(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner = running(store)
        other, other_owner = running(store)
        first, second = save(store, run, owner), save(store, run, owner)
        other_first = save(store, other, other_owner)
        assert first.checkpoint_sequence == other_first.checkpoint_sequence
        assert first.checkpoint_sequence < second.checkpoint_sequence
        assert store.list_checkpoints(run.run_id, limit=1) == [first]
        assert store.list_checkpoints(run.run_id, after_sequence=first.checkpoint_sequence, limit=1) == [second]
        assert store.latest_checkpoint(other.run_id) == other_first
        assert store.list_checkpoints(run.run_id, after_sequence=second.checkpoint_sequence) == []
        with pytest.raises(RecordNotFound):
            store.latest_checkpoint(uuid4())


def test_duplicate_id_and_authorization_do_not_write(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner = running(store)
        cp = draft(run)
        with pytest.raises(IntegrityViolation):
            store.save_checkpoint(cp, run.version, owner, run.owner_epoch)
        assert store.list_checkpoints(run.run_id) == []
        saved = save(store, run, owner, cp)
        with pytest.raises(DuplicateRecord):
            save(store, run, owner, cp)
        assert store.latest_checkpoint(run.run_id) == saved


def test_latest_corrupt_refuses_fallback_and_metadata_mismatch(tmp_path):
    path = tmp_path / "state.db"
    with SQLiteStore(path) as store:
        run, owner = running(store)
        first, second = save(store, run, owner), save(store, run, owner)
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA ignore_check_constraints = ON")
        db.execute("UPDATE checkpoints SET data=? WHERE checkpoint_id=?", ("{", str(second.checkpoint_id)))
    with SQLiteStore(path) as store:
        assert store.get_checkpoint(first.checkpoint_id) == first
        with pytest.raises(CorruptedRecord):
            store.latest_checkpoint(run.run_id)
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA ignore_check_constraints = ON")
        db.execute("UPDATE checkpoints SET data=? WHERE checkpoint_id=?", (second.to_json(), str(second.checkpoint_id)))
        db.execute("UPDATE checkpoints SET through_seq=through_seq+10 WHERE checkpoint_id=?", (str(second.checkpoint_id),))
    with SQLiteStore(path) as store:
        with pytest.raises(CorruptedRecord):
            store.get_checkpoint(second.checkpoint_id)


def test_missing_or_cross_run_associated_event_rejected(tmp_path):
    path = tmp_path / "state.db"
    with SQLiteStore(path) as store:
        run, owner = running(store)
        other, other_owner = running(store)
        item, other_item = save(store, run, owner), save(store, other, other_owner)
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM execution_events WHERE run_id=? AND seq=?", (str(run.run_id), item.through_seq))
    with SQLiteStore(path) as store:
        assert store.get_checkpoint(other_item.checkpoint_id) == other_item
        with pytest.raises(CorruptedRecord):
            store.get_checkpoint(item.checkpoint_id)


def test_configuration_mismatch_rejected_without_writes(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner = running(store)
        cp = draft(run)
        manifest = dict(cp.fingerprint_manifest)
        manifest["model"] = "different"
        bad = cp.model_copy(update={"fingerprint_manifest": manifest,
                                    "configuration_fingerprint": configuration_fingerprint(**manifest)})
        old_events = store.list_events(run.run_id)
        with pytest.raises(IntegrityViolation):
            save(store, run, owner, bad)
        assert store.list_events(run.run_id) == old_events
        assert store.list_checkpoints(run.run_id) == []


def test_wrong_owner_and_expired_lease_are_rejected(tmp_path, monkeypatch):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner = running(store)
        with pytest.raises(OwnershipConflict):
            store.save_checkpoint(draft(run), run.version, uuid4(), run.owner_epoch, allow_sensitive=True)
        with pytest.raises(OwnershipConflict):
            store.save_checkpoint(draft(run), run.version, owner, run.owner_epoch + 1, allow_sensitive=True)

        class FutureDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return run.lease_until + timedelta(seconds=1)

        monkeypatch.setattr("devagent.memory.sqlite_store.datetime", FutureDatetime)
        with pytest.raises(OwnershipConflict):
            save(store, run, owner)
        assert store.list_checkpoints(run.run_id) == []


def test_old_checkpoint_remains_valid_after_later_model_events(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner = running(store)
        saved = save(store, run, owner)
        store.append_event(event(run, EventType.MODEL_STARTED, round_number=1), owner, run.owner_epoch)
        assert store.get_checkpoint(saved.checkpoint_id) == saved
        assert store.latest_checkpoint(run.run_id) == saved


def test_historical_inflight_snapshot_ignores_later_completion(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner = running(store)
        operation_id = uuid4()
        target = Run.model_validate({**run.model_dump(), "version": run.version + 1,
                                     "attempted_model_rounds": 1})
        cp = draft(target).model_copy(update={"current_round": 1,
                                              "attempted_model_rounds": 1,
                                              "execution_cursor": "model_in_flight",
                                              "in_flight_operation_id": operation_id})
        started = event(run, EventType.MODEL_STARTED, operation_id=operation_id, round_number=1)
        saved = store.save_checkpoint(cp, run.version, owner, run.owner_epoch,
                                      run=target, event=started, allow_sensitive=True)
        finished = event(run, EventType.MODEL_FINISHED, operation_id=operation_id, round_number=1)
        store.append_event(finished, owner, run.owner_epoch)
        assert store.get_checkpoint(saved.checkpoint_id) == saved
        assert store.latest_checkpoint(run.run_id) == saved


@pytest.mark.parametrize("last_outcome", ["success", "unknown"])
def test_two_round_tool_id_reuse_and_outcome_consistency(tmp_path, last_outcome):
    path = tmp_path / "state.db"
    with SQLiteStore(path) as store:
        run, owner = running(store)
        responses, results, model_ids, tool_ids = [], [], [], {}
        history = [{"role": "system", "content": "system"},
                   {"role": "user", "content": run.task}]
        call_id = "same-provider-id"
        for round_number in (1, 2):
            model_op, tool_op = uuid4(), uuid4()
            model_ids.append(str(model_op))
            tool_ids[f"{round_number}:{call_id}"] = str(tool_op)
            store.append_event(event(run, EventType.MODEL_STARTED, round_number=round_number,
                                     operation_id=model_op), owner, run.owner_epoch)
            store.append_event(event(run, EventType.MODEL_FINISHED, round_number=round_number,
                                     operation_id=model_op, payload={"usage": None}), owner, run.owner_epoch)
            call = {"id": call_id, "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"}}
            response = {"role": "assistant", "content": None, "tool_calls": [call]}
            result = {"role": "tool", "tool_call_id": call_id, "content": '{"ok":true}'}
            responses.append(response)
            results.append(result)
            history.extend([response, result])
            waiting = transition_run(run, RunStatus.WAITING_TOOL)
            run, _ = store.transition_run_with_event(
                waiting, run.version, owner, run.owner_epoch,
                event(run, EventType.TOOL_STARTED, round_number=round_number,
                      operation_id=tool_op, tool_call_id=call_id, payload={"tool_name": "read_file"}),
            )
            active = transition_run(run, RunStatus.RUNNING)
            outcome = last_outcome if round_number == 2 else "success"
            run, _ = store.transition_run_with_event(
                active, run.version, owner, run.owner_epoch,
                event(run, EventType.TOOL_FINISHED, round_number=round_number,
                      operation_id=tool_op, tool_call_id=call_id, payload={"outcome": outcome}),
            )
        counted = Run.model_validate({**run.model_dump(), "version": run.version + 1,
                                      "attempted_model_rounds": 2, "completed_model_rounds": 2,
                                      "committed_tool_results": 2})
        run = store.update_run(counted, run.version, owner, run.owner_epoch)
        cp = draft(run).model_copy(update={
            "current_round": 2, "attempted_model_rounds": 2, "completed_model_rounds": 2,
            "committed_tool_count": 2, "execution_cursor": "tool_results_committed",
            "raw_history": history, "committed_model_responses": responses,
            "committed_tool_results": results, "model_operation_ids": model_ids,
            "model_operation_id": UUID(model_ids[-1]),
            "tool_operation_ids": tool_ids,
            "round_metrics": [{"round_number": 1, "usage": None}, {"round_number": 2, "usage": None}],
        })
        if last_outcome == "unknown":
            with pytest.raises(IntegrityViolation, match="tool outcome"):
                save(store, run, owner, cp)
            assert store.list_checkpoints(run.run_id) == []
            return
        saved = save(store, run, owner, cp)
        assert store.get_checkpoint(saved.checkpoint_id) == saved
    with SQLiteStore(path) as reopened:
        assert reopened.get_checkpoint(saved.checkpoint_id) == saved
        assert len(saved.committed_tool_results) == 2
        assert saved.tool_operation_ids == tool_ids


def test_model_started_event_cannot_be_omitted_from_snapshot(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner = running(store)
        baseline = store.list_events(run.run_id)
        started = event(run, EventType.MODEL_STARTED, operation_id=uuid4(), round_number=1)
        with pytest.raises(IntegrityViolation):
            store.save_checkpoint(draft(run), run.version, owner, run.owner_epoch,
                                  event=started, allow_sensitive=True)
        assert store.get_run(run.run_id) == run
        assert store.list_events(run.run_id) == baseline
        assert store.list_checkpoints(run.run_id) == []


def test_completed_model_events_cannot_be_omitted_from_snapshot(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner = running(store)
        op = uuid4()
        store.append_event(event(run, EventType.MODEL_STARTED, operation_id=op, round_number=1),
                           owner, run.owner_epoch)
        store.append_event(event(run, EventType.MODEL_FINISHED, operation_id=op, round_number=1),
                           owner, run.owner_epoch)
        baseline = store.list_events(run.run_id)
        with pytest.raises(IntegrityViolation):
            save(store, run, owner)
        assert store.get_run(run.run_id) == run
        assert store.list_events(run.run_id) == baseline
        assert store.list_checkpoints(run.run_id) == []


def test_oversize_mutated_draft_is_rejected_before_model_dump(tmp_path, monkeypatch):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner = running(store)
        cp = draft(run)
        cp.raw_history[1]["content"] = "x" * (MAX_CHECKPOINT_BYTES + 1)
        baseline = store.list_events(run.run_id)
        calls = []
        original = Checkpoint.model_dump

        def spy(self, *args, **kwargs):
            calls.append(True)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Checkpoint, "model_dump", spy)
        with pytest.raises(CheckpointTooLarge):
            store.save_checkpoint(cp, run.version, owner, run.owner_epoch, allow_sensitive=True)
        assert calls == []
        assert store.get_run(run.run_id) == run
        assert store.list_events(run.run_id) == baseline
        assert store.list_checkpoints(run.run_id) == []


def test_unknown_event_usage_cannot_be_recorded_as_zero(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner = running(store)
        op = uuid4()
        store.append_event(event(run, EventType.MODEL_STARTED, operation_id=op, round_number=1),
                           owner, run.owner_epoch)
        store.append_event(event(run, EventType.MODEL_FINISHED, operation_id=op, round_number=1,
                                 payload={"usage": None}), owner, run.owner_epoch)
        target = Run.model_validate({**run.model_dump(), "version": run.version + 1,
                                     "attempted_model_rounds": 1, "completed_model_rounds": 1})
        run = store.update_run(target, run.version, owner, run.owner_epoch)
        zero_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        response = {"role": "assistant", "content": "synthetic response"}
        cp = draft(run).model_copy(update={
            "current_round": 1, "attempted_model_rounds": 1, "completed_model_rounds": 1,
            "execution_cursor": "model_response_committed", "model_operation_id": op,
            "model_operation_ids": [str(op)], "usage": zero_usage,
            "round_metrics": [{"round_number": 1, "usage": zero_usage}],
            "committed_model_responses": [response],
            "raw_history": [{"role": "system", "content": "system"},
                            {"role": "user", "content": run.task}, response],
        })
        baseline = store.list_events(run.run_id)
        with pytest.raises(IntegrityViolation, match="usage"):
            save(store, run, owner, cp)
        assert store.get_run(run.run_id) == run
        assert store.list_events(run.run_id) == baseline
        assert store.list_checkpoints(run.run_id) == []

def test_recovery_inspection_at_tip(tmp_path):
    path = tmp_path / "recovery.db"

    with SQLiteStore(path) as store:
        run, owner = running(store)
        saved = save(store, run, owner)

    # reopen the database to verify persisted state
    with SQLiteStore(path) as store:
        result = inspect_checkpoint_history(
            store,
            run.run_id,
        )

        assert result == CheckpointHistoryStatus.AT_TIP
        assert store.latest_checkpoint(run.run_id) == saved

def test_recovery_inspection_with_later_events(tmp_path):
    with SQLiteStore(tmp_path / "recovery.db") as store:
        run, owner = running(store)
        saved = save(store, run, owner)

        operation_id = uuid4()

        started = event(
            run,
            EventType.MODEL_STARTED,
            operation_id=operation_id,
            round_number=1,
        )

        store.append_event(
            started,
            owner,
            run.owner_epoch,
        )

        finished = event(
            run,
            EventType.MODEL_FINISHED,
            operation_id=operation_id,
            round_number=1,
        )

        store.append_event(
            finished,
            owner,
            run.owner_epoch,
        )

        original_events = store.list_events(run.run_id)
        original_run = store.get_run(run.run_id)

        result = inspect_checkpoint_history(
            store,
            run.run_id,
            page_size=1,
        )

        assert result == (
            CheckpointHistoryStatus.HAS_LATER_EVENTS
        )

        assert store.latest_checkpoint(run.run_id) == saved
        assert store.list_events(run.run_id) == original_events
        assert store.get_run(run.run_id) == original_run

def test_recovery_inspection_event_limit(tmp_path):
    with SQLiteStore(tmp_path / "recovery.db") as store:
        run, owner = running(store)
        save(store, run, owner)

        store.append_event(
            event(
                run,
                EventType.MODEL_STARTED,
                round_number=1,
            ),
            owner,
            run.owner_epoch,
        )

        with pytest.raises(
            InvalidRecoveryState,
            match="inspection limit",
        ):
            inspect_checkpoint_history(
                store,
                run.run_id,
                max_events=1,
            )

def test_recovery_inspection_corrupt_checkpoint(tmp_path):
    path = tmp_path / "recovery.db"

    with SQLiteStore(path) as store:
        run, owner = running(store)

        first = save(store, run, owner)
        latest = save(store, run, owner)

    # simulate checkpoint corruption in a temporary database
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA ignore_check_constraints = ON")

        db.execute(
            "UPDATE checkpoints SET data = ? "
            "WHERE checkpoint_id = ?",
            ("{", str(latest.checkpoint_id)),
        )

    with SQLiteStore(path) as store:
        assert store.get_checkpoint(
            first.checkpoint_id
        ) == first

        with pytest.raises(CorruptedRecord):
            inspect_checkpoint_history(
                store,
                run.run_id,
            )

def test_recovery_inspection_stale_run_version(tmp_path):
    with SQLiteStore(tmp_path / "recovery.db") as store:
        run, owner = running(store)
        save(store, run, owner)

        updated = Run.model_validate({
            **run.model_dump(),
            "version": run.version + 1,
        })

        store.update_run(
            updated,
            run.version,
            owner,
            run.owner_epoch,
        )

        with pytest.raises(
            InvalidRecoveryState,
            match="current run version",
        ):
            inspect_checkpoint_history(
                store,
                run.run_id,
            )

def test_recovery_inspection_without_checkpoint(tmp_path):
    with SQLiteStore(tmp_path / "recovery.db") as store:
        run, owner = running(store)

        with pytest.raises(InvalidRecoveryState):
            inspect_checkpoint_history(
                store,
                run.run_id,
            )

def test_recover_model_budget_from_store(tmp_path):
    path = tmp_path / "model-budget.db"

    with SQLiteStore(path) as store:
        run, owner = running(store)
        save(store, run, owner)

    # reopen persisted execution state
    with SQLiteStore(path) as store:
        current = store.get_run(run.run_id)
        checkpoint = store.latest_checkpoint(run.run_id)

        budget = recover_model_round_budget(
            run=current,
            checkpoint=checkpoint,
        )

        assert budget.max_steps == current.max_steps
        assert budget.attempted_rounds == 0
        assert budget.completed_rounds == 0
        assert budget.remaining_rounds == current.max_steps


def test_recover_model_budget_wrong_run(tmp_path):
    with SQLiteStore(tmp_path / "model-budget.db") as store:
        run, owner = running(store)
        checkpoint = save(store, run, owner)

        other = run.model_copy(
            update={"run_id": uuid4()}
        )

        with pytest.raises(
            InvalidRecoveryState,
            match="different run",
        ):
            recover_model_round_budget(
                run=other,
                checkpoint=checkpoint,
            )


def test_recover_model_budget_stale_version(tmp_path):
    with SQLiteStore(tmp_path / "model-budget.db") as store:
        run, owner = running(store)
        checkpoint = save(store, run, owner)

        newer = run.model_copy(
            update={"version": run.version + 1}
        )

        with pytest.raises(
            InvalidRecoveryState,
            match="run version",
        ):
            recover_model_round_budget(
                run=newer,
                checkpoint=checkpoint,
            )


def test_recover_model_budget_changed_max_steps(tmp_path):
    with SQLiteStore(tmp_path / "model-budget.db") as store:
        run, owner = running(store)
        checkpoint = save(store, run, owner)

        changed = run.model_copy(
            update={"max_steps": run.max_steps + 5}
        )

        with pytest.raises(
            InvalidRecoveryState,
            match="max_steps",
        ):
            recover_model_round_budget(
                run=changed,
                checkpoint=checkpoint,
            )


def test_model_recovery_from_store(tmp_path):
    path = tmp_path / "model-recovery.db"

    with SQLiteStore(path) as store:
        run, owner = running(store)
        save(store, run, owner)

    # reopen persisted state
    with SQLiteStore(path) as store:
        with store.transaction():
            current = store.get_run(run.run_id)

            checkpoint = store.latest_checkpoint(
                run.run_id
            )

            events = store.list_events(
                run.run_id,
                limit=1000,
            )

            report = recover_model_operations(
                run=current,
                checkpoint=checkpoint,
                events=events,
            )

        assert report.budget.attempted_rounds == 0
        assert report.budget.remaining_rounds == (
            current.max_steps
        )

        assert report.rounds == ()
        assert report.known_usage is None
        assert not report.requires_reconciliation


def persist_recovery_scenario(
    store,
    scenario,
):
    """persist synthetic execution boundaries atomically."""

    run, owner = running(store)

    history = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": run.task},
    ]

    responses = []
    results = []
    metrics = []
    model_ids = []
    tool_ids = {}

    def persist(
        target,
        execution_event,
        cursor,
        *,
        pending=(),
        operation_id=None,
        tool_call_id=None,
    ):
        nonlocal run

        cp = draft(target).model_copy(
            update={
                "current_round": (
                    target.attempted_model_rounds
                ),
                "attempted_model_rounds": (
                    target.attempted_model_rounds
                ),
                "completed_model_rounds": (
                    target.completed_model_rounds
                ),
                "committed_tool_count": len(results),
                "run_status": target.status,
                "execution_cursor": cursor,
                "raw_history": list(history),
                "committed_model_responses": (
                    list(responses)
                ),
                "committed_tool_results": list(results),
                "model_operation_ids": list(model_ids),
                "model_operation_id": (
                    UUID(model_ids[-1])
                    if model_ids
                    else None
                ),
                "tool_operation_ids": dict(tool_ids),
                "round_metrics": list(metrics),
                "usage": (
                    metrics[-1]["usage"]
                    if metrics
                    else None
                ),
                "pending_tools": list(pending),
                "in_flight_operation_id": operation_id,
                "in_flight_tool_call_id": tool_call_id,
            }
        )

        saved = store.save_checkpoint(
            cp,
            run.version,
            owner,
            run.owner_epoch,
            run=target,
            event=execution_event,
            allow_sensitive=True,
        )

        run = store.get_run(run.run_id)

        return saved

    saved = save(store, run, owner)

    for number in (1, 2):

        model_op = uuid4()
        tool_op = uuid4()

        # persist model invocation before external execution
        target = run.model_copy(
            update={
                "version": run.version + 1,
                "attempted_model_rounds": number,
            }
        )

        saved = persist(
            target,
            event(
                run,
                EventType.MODEL_STARTED,
                operation_id=model_op,
                round_number=number,
            ),
            "model_in_flight",
            operation_id=model_op,
        )

        if (
            number == 2
            and scenario == "model_in_flight"
        ):
            return run, saved, owner

        # simulate measured provider usage
        usage = {
            "prompt_tokens": 7 * number,
            "completion_tokens": 2 * number,
            "total_tokens": 9 * number,
        }

        if (
            number == 2
            and scenario == "unknown_usage"
        ):
            usage = None

        call = {
            "id": "same-call",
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

        responses.append(response)
        history.append(response)
        model_ids.append(str(model_op))

        tool_ids[f"{number}:same-call"] = str(
            tool_op
        )

        metrics.append({
            "round_number": number,
            "usage": usage,
        })

        # commit the model response and pending tool
        target = run.model_copy(
            update={
                "version": run.version + 1,
                "completed_model_rounds": number,
            }
        )

        saved = persist(
            target,
            event(
                run,
                EventType.MODEL_FINISHED,
                operation_id=model_op,
                round_number=number,
                payload={"usage": usage},
            ),
            "tools_pending",
            pending=[call],
        )

        if (
            number == 2
            and scenario == "tools_pending"
        ):
            return run, saved, owner

        # persist the tool invocation before execution
        target = transition_run(
            run,
            RunStatus.WAITING_TOOL,
        )

        saved = persist(
            target,
            event(
                run,
                EventType.TOOL_STARTED,
                operation_id=tool_op,
                round_number=number,
                tool_call_id="same-call",
                payload={
                    "tool_name": "read_file",
                },
            ),
            "tool_in_flight",
            operation_id=tool_op,
            tool_call_id="same-call",
        )

        if (
            number == 2
            and scenario == "tool_in_flight"
        ):
            return run, saved, owner

        # simulate a successful tool result
        result = {
            "role": "tool",
            "tool_call_id": "same-call",
            "content": '{"ok":true,"data":"synthetic"}',
        }

        results.append(result)
        history.append(result)

        target = transition_run(
            run,
            RunStatus.RUNNING,
        ).model_copy(
            update={
                "committed_tool_results": len(results),
            }
        )

        saved = persist(
            target,
            event(
                run,
                EventType.TOOL_FINISHED,
                operation_id=tool_op,
                round_number=number,
                tool_call_id="same-call",
                payload={"outcome": "success"},
            ),
            "tool_results_committed",
        )

    return run, saved, owner


@pytest.mark.parametrize(
    (
        "scenario",
        "completed",
        "known_tokens",
        "unknown_usage",
        "reusable",
        "pending",
        "unresolved",
    ),
    [
        (
            "tool_results_committed",
            2, 27, 0, 2, 0, 0,
        ),
        (
            "tools_pending",
            2, 27, 0, 1, 1, 0,
        ),
        (
            "tool_in_flight",
            2, 27, 0, 1, 0, 1,
        ),
        (
            "model_in_flight",
            1, 9, 1, 1, 0, 0,
        ),
        (
            "unknown_usage",
            2, 9, 1, 2, 0, 0,
        ),
    ],
)
def test_persistent_recovery_scenario(
    tmp_path,
    scenario,
    completed,
    known_tokens,
    unknown_usage,
    reusable,
    pending,
    unresolved,
):
    path = tmp_path / "persistent-recovery.db"

    with SQLiteStore(path) as store:
        run, saved, owner = (
            persist_recovery_scenario(
                store,
                scenario,
            )
        )

    # reopen the database after simulated interruption
    with SQLiteStore(path) as store:
        with store.transaction():
            current = store.get_run(run.run_id)

            checkpoint = store.latest_checkpoint(
                run.run_id
            )

            events = store.list_events(
                run.run_id,
                limit=1000,
            )

            latest = store.latest_event(
                run.run_id
            )

            assert latest.seq == len(events)
            assert latest.seq == checkpoint.through_seq

            model_report = recover_model_operations(
                run=current,
                checkpoint=checkpoint,
                events=events,
            )

            tool_report = recover_tool_operations(
                run=current,
                checkpoint=checkpoint,
                events=events,
            )

            assert checkpoint == saved

            # verify original model round budget
            assert model_report.budget.attempted_rounds == 2

            assert (
                model_report.budget.completed_rounds
                == completed
            )

            assert (
                model_report.budget.remaining_rounds
                == current.max_steps - 2
            )

            # verify measured usage without double counting
            assert (
                model_report.known_usage.total_tokens
                == known_tokens
            )

            assert (
                model_report.unknown_usage_rounds
                == unknown_usage
            )

            assert (
                model_report.usage_complete
                == (unknown_usage == 0)
            )

            assert (
                model_report.requires_reconciliation
                == (scenario == "model_in_flight")
            )

            # verify tool recovery classifications
            assert len(tool_report.reusable_tools) == reusable
            assert len(tool_report.pending_tools) == pending
            assert len(tool_report.unresolved_tools) == unresolved

            assert tool_report.requires_reconciliation == (
                unresolved > 0
            )

            # verify repeated provider call ids remain distinct
            if len(tool_report.tools) == 2:
                first, second = tool_report.tools

                assert first.key == "1:same-call"
                assert second.key == "2:same-call"

                assert (
                    first.operation_id
                    != second.operation_id
                )

            for tool in tool_report.reusable_tools:
                assert tool.result is not None

                assert (
                    tool.action
                    == RecoveryAction.REUSE_RESULT
                )

            # verify recovery inspection performs no writes
            assert store.get_run(run.run_id) == current

            assert store.list_events(
                run.run_id,
                limit=1000,
            ) == events

            assert store.latest_checkpoint(
                run.run_id
            ) == checkpoint


def test_persistent_recovery_rejects_later_event(
    tmp_path,
):
    path = tmp_path / "stale-recovery.db"

    with SQLiteStore(path) as store:
        run, saved, owner = (
            persist_recovery_scenario(
                store,
                "tool_results_committed",
            )
        )

        # simulate an invocation without a newer checkpoint
        store.append_event(
            event(
                run,
                EventType.MODEL_STARTED,
                operation_id=uuid4(),
                round_number=3,
            ),
            owner,
            run.owner_epoch,
        )

    with SQLiteStore(path) as store:
        status = inspect_checkpoint_history(
            store,
            run.run_id,
            page_size=1,
        )

        assert status == (
            CheckpointHistoryStatus.HAS_LATER_EVENTS
        )

        with store.transaction():
            current = store.get_run(run.run_id)

            checkpoint = store.latest_checkpoint(
                run.run_id
            )

            events = store.list_events(
                run.run_id,
                limit=1000,
            )

            assert checkpoint == saved

            with pytest.raises(
                InvalidRecoveryState,
                match="incomplete or newer event history",
            ):
                recover_model_operations(
                    run=current,
                    checkpoint=checkpoint,
                    events=events,
                )

            with pytest.raises(InvalidRecoveryState):
                recover_tool_operations(
                    run=current,
                    checkpoint=checkpoint,
                    events=events,
                )


@pytest.mark.parametrize(
    "scenario",
    [
        "tool_results_committed",
        "tool_in_flight",
        "model_in_flight",
    ],
)
def test_lease_renewal_preserves_execution(
    tmp_path,
    scenario,
):
    path = tmp_path / "lease.db"

    with SQLiteStore(path) as store, SQLiteStore(path) as other:
        run, checkpoint, owner = (
            persist_recovery_scenario(
                store,
                scenario,
            )
        )

        new_expiry = (
            run.lease_until
            + timedelta(minutes=1)
        )

        renewed, saved = store.renew_run_lease(
            run.run_id,
            run.version,
            owner,
            run.owner_epoch,
            new_expiry,
            allow_sensitive=True,
        )

        assert renewed.owner_id == owner
        assert renewed.owner_epoch == run.owner_epoch
        assert renewed.version == run.version + 1
        assert renewed.lease_until == new_expiry

        assert renewed.status == run.status
        assert renewed.max_steps == run.max_steps

        assert (
            renewed.attempted_model_rounds
            == run.attempted_model_rounds
        )

        assert (
            renewed.completed_model_rounds
            == run.completed_model_rounds
        )

        assert (
            renewed.committed_tool_results
            == run.committed_tool_results
        )

        assert saved.checkpoint_id != checkpoint.checkpoint_id
        assert saved.run_version == renewed.version
        assert saved.through_seq == checkpoint.through_seq + 1

        # only checkpoint metadata should change
        excluded = {
            "checkpoint_id",
            "created_at",
            "run_version",
            "through_seq",
            "checkpoint_sequence",
            "checksum",
        }

        assert saved.model_dump(
            exclude=excluded
        ) == checkpoint.model_dump(
            exclude=excluded
        )

        assert other.get_run(run.run_id) == renewed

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

        # verify that renewal preserves recovery eligibility
        model_report = recover_model_operations(
            run=renewed,
            checkpoint=saved,
            events=events,
        )

        tool_report = recover_tool_operations(
            run=renewed,
            checkpoint=saved,
            events=events,
        )

        assert model_report.budget.attempted_rounds == 2

        assert model_report.requires_reconciliation == (
            scenario == "model_in_flight"
        )

        assert tool_report.requires_reconciliation == (
            scenario == "tool_in_flight"
        )

        assert store.check_run_fence(
            renewed.run_id,
            renewed.version,
            owner,
            renewed.owner_epoch,
        ) == renewed

        # reject a stale request from another connection
        with pytest.raises(VersionConflict):
            other.renew_run_lease(
                run.run_id,
                run.version,
                owner,
                run.owner_epoch,
                new_expiry + timedelta(minutes=1),
                allow_sensitive=True,
            )


@pytest.mark.parametrize(
    "problem",
    [
        "wrong_owner",
        "wrong_epoch",
        "stale_version",
    ],
)
def test_execution_fence_rejects_stale_requests(
    tmp_path,
    problem,
):
    with SQLiteStore(tmp_path / "fence.db") as store:
        run, owner = running(store)

        version = run.version
        epoch = run.owner_epoch

        if problem == "wrong_owner":
            owner = uuid4()

        elif problem == "wrong_epoch":
            epoch += 1

        elif problem == "stale_version":
            version -= 1

        expected_error = (
            VersionConflict
            if problem == "stale_version"
            else OwnershipConflict
        )

        with pytest.raises(expected_error):
            store.check_run_fence(
                run.run_id,
                version,
                owner,
                epoch,
            )


@pytest.mark.parametrize(
    "problem",
    [
        "same_expiry",
        "earlier_expiry",
        "naive_datetime",
    ],
)
def test_lease_renewal_invalid_expiry(
    tmp_path,
    problem,
):
    with SQLiteStore(tmp_path / "lease.db") as store:
        run, owner = running(store)
        checkpoint = save(store, run, owner)

        expiry = run.lease_until

        if problem == "earlier_expiry":
            expiry -= timedelta(seconds=1)

        elif problem == "naive_datetime":
            expiry = expiry.replace(tzinfo=None)

        with pytest.raises(ValueError):
            store.renew_run_lease(
                run.run_id,
                run.version,
                owner,
                run.owner_epoch,
                expiry,
                allow_sensitive=True,
            )

        assert store.get_run(run.run_id) == run

        assert store.latest_checkpoint(
            run.run_id
        ) == checkpoint


def test_lease_renewal_rejects_expired_owner(
    tmp_path,
    monkeypatch,
):
    with SQLiteStore(tmp_path / "lease.db") as store:
        run, owner = running(store)
        checkpoint = save(store, run, owner)

        class FutureDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return (
                    run.lease_until
                    + timedelta(seconds=1)
                )

        # simulate expiry without waiting in real time
        monkeypatch.setattr(
            "devagent.memory.sqlite_store.datetime",
            FutureDatetime,
        )

        with pytest.raises(OwnershipConflict):
            store.check_run_fence(
                run.run_id,
                run.version,
                owner,
                run.owner_epoch,
            )

        with pytest.raises(OwnershipConflict):
            store.renew_run_lease(
                run.run_id,
                run.version,
                owner,
                run.owner_epoch,
                run.lease_until + timedelta(minutes=1),
                allow_sensitive=True,
            )

        assert store.get_run(run.run_id) == run

        assert store.latest_checkpoint(
            run.run_id
        ) == checkpoint


def test_lease_renewal_requires_checkpoint(
    tmp_path,
):
    with SQLiteStore(tmp_path / "lease.db") as store:
        run, owner = running(store)

        with pytest.raises(
            IntegrityViolation,
            match="requires a checkpoint",
        ):
            store.renew_run_lease(
                run.run_id,
                run.version,
                owner,
                run.owner_epoch,
                run.lease_until + timedelta(minutes=1),
                allow_sensitive=True,
            )

        assert store.get_run(run.run_id) == run


def test_lease_renewal_rejects_later_event(
    tmp_path,
):
    with SQLiteStore(tmp_path / "lease.db") as store:
        run, owner = running(store)
        checkpoint = save(store, run, owner)

        store.append_event(
            event(
                run,
                EventType.MODEL_STARTED,
                operation_id=uuid4(),
                round_number=1,
            ),
            owner,
            run.owner_epoch,
        )

        with pytest.raises(
            IntegrityViolation,
            match="current event history",
        ):
            store.renew_run_lease(
                run.run_id,
                run.version,
                owner,
                run.owner_epoch,
                run.lease_until + timedelta(minutes=1),
                allow_sensitive=True,
            )

        assert store.get_run(run.run_id) == run

        assert store.latest_checkpoint(
            run.run_id
        ) == checkpoint


def test_lease_renewal_rolls_back_checkpoint_failure(
    tmp_path,
    monkeypatch,
):
    with SQLiteStore(tmp_path / "lease.db") as store:
        run, owner = running(store)
        checkpoint = save(store, run, owner)

        original_events = store.list_events(
            run.run_id,
            limit=1000,
        )

        original_save = store.save_checkpoint

        def failing_save(*args, **kwargs):
            # inject a failure after checkpoint insertion
            original_save(*args, **kwargs)

            raise IntegrityViolation(
                "synthetic checkpoint failure"
            )

        monkeypatch.setattr(
            store,
            "save_checkpoint",
            failing_save,
        )

        with pytest.raises(
            IntegrityViolation,
            match="synthetic checkpoint failure",
        ):
            store.renew_run_lease(
                run.run_id,
                run.version,
                owner,
                run.owner_epoch,
                run.lease_until + timedelta(minutes=1),
                allow_sensitive=True,
            )

        # verify that all writes were rolled back
        assert store.get_run(run.run_id) == run

        assert store.latest_checkpoint(
            run.run_id
        ) == checkpoint

        assert store.list_events(
            run.run_id,
            limit=1000,
        ) == original_events


def test_lease_renewal_requires_persistence_consent(
    tmp_path,
):
    with SQLiteStore(tmp_path / "lease.db") as store:
        run, owner = running(store)
        checkpoint = save(store, run, owner)

        with pytest.raises(
            IntegrityViolation,
            match="authorization required",
        ):
            store.renew_run_lease(
                run.run_id,
                run.version,
                owner,
                run.owner_epoch,
                run.lease_until + timedelta(minutes=1),
            )

        assert store.get_run(run.run_id) == run

        assert store.latest_checkpoint(
            run.run_id
        ) == checkpoint


def test_execution_fence_rejects_interrupted_run(
    tmp_path,
):
    with SQLiteStore(tmp_path / "fence.db") as store:
        run, owner = running(store)

        interrupted = transition_run(
            run,
            RunStatus.INTERRUPTED,
        )

        store.transition_run_with_event(
            interrupted,
            run.version,
            owner,
            run.owner_epoch,
            event(
                run,
                EventType.RUN_INTERRUPTED,
            ),
        )

        current = store.get_run(run.run_id)

        assert current.status == RunStatus.INTERRUPTED

        with pytest.raises(
            OwnershipConflict,
            match="not in an executable state",
        ):
            store.check_run_fence(
                current.run_id,
                current.version,
                owner,
                current.owner_epoch,
            )

        with pytest.raises(OwnershipConflict):
            store.renew_run_lease(
                current.run_id,
                current.version,
                owner,
                current.owner_epoch,
                current.lease_until + timedelta(minutes=1),
                allow_sensitive=True,
            )