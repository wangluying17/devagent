"""Atomic checkpoint transactions with synthetic local state."""
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from devagent.memory.models import Checkpoint, EventType, ExecutionEvent, Run, RunStatus, Session
from devagent.memory.checkpoint import configuration_fingerprint
from devagent.memory.sqlite_store import SQLiteStore
from devagent.memory.store import IntegrityViolation, OwnershipConflict, StorageError, VersionConflict
from devagent.runtime.state import transition_run


def evt(run, kind):
    return ExecutionEvent(run_id=run.run_id, seq=1, event_type=kind)


def setup_run(store):
    session = Session()
    store.create_session(session)
    run = Run(session_id=session.session_id, task="synthetic task", workspace="workspace")
    store.create_run_with_event(run, evt(run, EventType.RUN_CREATED))
    owner = uuid4()
    run = store.acquire_run(run.run_id, run.version, owner, datetime.now(timezone.utc) + timedelta(minutes=3))
    return run, owner


def checkpoint(run):
    config = run.execution_config
    manifest = dict(provider=config.provider, model=config.model, retrieval=config.retrieval,
                    max_steps=run.max_steps, token_budget=config.token_budget,
                    workspace_identifier=run.workspace, system_prompt_digest=None,
                    skill_digest=None, tool_schema_digest=None, embedding_model=None,
                    reserved_output_tokens=config.reserved_output_tokens)
    return Checkpoint(
        run_id=run.run_id, through_seq=1, checkpoint_sequence=1,
        current_round=0, execution_cursor="before_model",
        configuration_fingerprint=configuration_fingerprint(**manifest), fingerprint_manifest=manifest,
        workspace_fingerprint=None, run_version=run.version,
        attempted_model_rounds=0, completed_model_rounds=0,
        committed_tool_count=0, max_steps=run.max_steps,
        original_task=run.task, original_system_prompt="system",
        raw_history=[{"role": "system", "content": "system"},
                     {"role": "user", "content": run.task}],
    )


def save_transition(store, run, owner):
    target = transition_run(run, RunStatus.RUNNING)
    return store.save_checkpoint(checkpoint(target), run.version, owner, run.owner_epoch,
                                 run=target, event=evt(run, EventType.RUN_STARTED),
                                 allow_sensitive=True)


def test_run_event_and_checkpoint_commit_together(tmp_path):
    path = tmp_path / "state.db"
    with SQLiteStore(path) as store:
        run, owner = setup_run(store)
        saved = save_transition(store, run, owner)
        updated = store.get_run(run.run_id)
        events = store.list_events(run.run_id)
        assert updated.status is RunStatus.RUNNING
        assert updated.version == run.version + 1
        assert [item.event_type for item in events] == [EventType.RUN_CREATED, EventType.RUN_STARTED, EventType.CHECKPOINT_CREATED]
        assert saved.through_seq == events[-1].seq
        assert events[-1].payload["checkpoint_id"] == str(saved.checkpoint_id)
        assert saved.run_id == run.run_id
        assert store.get_checkpoint(saved.checkpoint_id) == saved
    with SQLiteStore(path) as store:
        assert store.get_checkpoint(saved.checkpoint_id) == saved


@pytest.mark.parametrize("fault", ["run", "call_event", "checkpoint", "checkpoint_event"])
def test_each_injected_write_failure_rolls_back_everything(tmp_path, monkeypatch, fault):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner = setup_run(store)
        previous_events = store.list_events(run.run_id)
        execute = store._execute
        event_inserts = 0

        def fail(sql, values=()):
            nonlocal event_inserts
            if "INSERT INTO execution_events" in sql:
                event_inserts += 1
                if (fault == "call_event" and event_inserts == 1) or (fault == "checkpoint_event" and event_inserts == 2):
                    raise IntegrityViolation("injected event failure")
            if fault == "checkpoint" and "INSERT INTO checkpoints" in sql:
                raise IntegrityViolation("injected checkpoint failure")
            if fault == "run" and "UPDATE runs SET status=" in sql:
                raise IntegrityViolation("injected run failure")
            return execute(sql, values)

        monkeypatch.setattr(store, "_execute", fail)
        with pytest.raises(IntegrityViolation):
            save_transition(store, run, owner)
        assert store.get_run(run.run_id) == run
        assert store.list_events(run.run_id) == previous_events
        assert store.list_checkpoints(run.run_id) == []
        monkeypatch.setattr(store, "_execute", execute)
        saved = save_transition(store, run, owner)
        assert saved.through_seq == 3
        assert store.get_run(run.run_id).version == run.version + 1


def test_outer_rollback_and_caught_failure_are_atomic(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner = setup_run(store)
        previous_events = store.list_events(run.run_id)
        with pytest.raises(RuntimeError):
            with store.transaction():
                save_transition(store, run, owner)
                raise RuntimeError("synthetic rollback")
        assert store.get_run(run.run_id) == run
        assert store.list_events(run.run_id) == previous_events
        assert store.list_checkpoints(run.run_id) == []
        with pytest.raises(StorageError):
            with store.transaction():
                save_transition(store, run, owner)
                try:
                    store.save_checkpoint(checkpoint(run), run.version, uuid4(), run.owner_epoch,
                                          allow_sensitive=True)
                except StorageError:
                    pass
        assert store.get_run(run.run_id) == run
        assert store.list_events(run.run_id) == previous_events
        assert store.list_checkpoints(run.run_id) == []


def test_unauthorized_or_stale_checkpoint_leaves_no_partial_writes(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner = setup_run(store)
        baseline = store.list_events(run.run_id)
        candidate = transition_run(run, RunStatus.RUNNING)
        for bad_owner, bad_epoch, version, error in [
            (uuid4(), run.owner_epoch, run.version, OwnershipConflict),
            (owner, run.owner_epoch + 1, run.version, OwnershipConflict),
            (owner, run.owner_epoch, run.version + 1, VersionConflict),
        ]:
            with pytest.raises(error):
                store.save_checkpoint(checkpoint(candidate), version, bad_owner, bad_epoch,
                                      run=candidate, event=evt(run, EventType.RUN_STARTED),
                                      allow_sensitive=True)
        assert store.get_run(run.run_id) == run
        assert store.list_events(run.run_id) == baseline
        assert store.list_checkpoints(run.run_id) == []


def test_failed_final_snapshot_and_no_later_save(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner = setup_run(store)
        failed = transition_run(run, RunStatus.FAILED)
        saved = store.save_checkpoint(checkpoint(failed), run.version, owner, run.owner_epoch,
                                      run=failed, event=evt(run, EventType.RUN_FAILED),
                                      allow_sensitive=True)
        assert store.get_run(run.run_id).status is RunStatus.FAILED
        assert store.get_checkpoint(saved.checkpoint_id) == saved
        with pytest.raises(IntegrityViolation):
            store.save_checkpoint(checkpoint(failed), failed.version, owner, failed.owner_epoch,
                                  allow_sensitive=True)


def test_model_started_counter_and_inflight_checkpoint_commit_together(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner = setup_run(store)
        run, _ = store.transition_run_with_event(transition_run(run, RunStatus.RUNNING),
                                                 run.version, owner, run.owner_epoch,
                                                 evt(run, EventType.RUN_STARTED))
        target = Run.model_validate({**run.model_dump(), "version": run.version + 1,
                                     "attempted_model_rounds": 1})
        operation_id = uuid4()
        item = ExecutionEvent(run_id=run.run_id, seq=1, event_type=EventType.MODEL_STARTED,
                              operation_id=operation_id, round_number=1)
        cp = checkpoint(target).model_copy(update={"current_round": 1,
                                                  "execution_cursor": "model_in_flight",
                                                  "attempted_model_rounds": 1,
                                                  "in_flight_operation_id": operation_id})
        saved = store.save_checkpoint(cp, run.version, owner, run.owner_epoch,
                                      run=target, event=item, allow_sensitive=True)
        assert store.get_run(run.run_id).attempted_model_rounds == 1
        assert store.get_run(run.run_id).version == run.version + 1
        assert store.get_checkpoint(saved.checkpoint_id).in_flight_operation_id == operation_id
