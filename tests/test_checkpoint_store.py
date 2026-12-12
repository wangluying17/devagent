"""Checkpoint store behavior with synthetic state and temporary databases."""
from datetime import datetime, timedelta, timezone
import sqlite3
from uuid import UUID, uuid4

import pytest

from devagent.memory.checkpoint import CheckpointTooLarge, MAX_CHECKPOINT_BYTES, configuration_fingerprint
from devagent.memory.models import Checkpoint, EventType, ExecutionEvent, Run, RunStatus, Session
from devagent.memory.sqlite_store import SQLiteStore
from devagent.memory.store import CorruptedRecord, DuplicateRecord, IntegrityViolation, OwnershipConflict, RecordNotFound
from devagent.runtime.state import transition_run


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
