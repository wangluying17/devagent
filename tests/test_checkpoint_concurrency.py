"""Checkpoint consistency across separate SQLite connections."""
from datetime import datetime, timedelta, timezone
from queue import Queue
from threading import Barrier, Thread
from uuid import uuid4

import pytest

from devagent.memory.models import Checkpoint, EventType, ExecutionEvent, Run, RunStatus, Session
from devagent.memory.checkpoint import configuration_fingerprint
from devagent.memory.sqlite_store import SQLiteStore
from devagent.memory.store import OwnershipConflict
from devagent.runtime.state import transition_run


def event(run, kind):
    return ExecutionEvent(run_id=run.run_id, seq=1, event_type=kind)


def setup_run(store):
    session = Session()
    store.create_session(session)
    run = Run(session_id=session.session_id, task="synthetic task", workspace="workspace")
    store.create_run_with_event(run, event(run, EventType.RUN_CREATED))
    owner = uuid4()
    run = store.acquire_run(run.run_id, run.version, owner, datetime.now(timezone.utc) + timedelta(minutes=3))
    running, _ = store.transition_run_with_event(transition_run(run, RunStatus.RUNNING),
                                                 run.version, owner, run.owner_epoch,
                                                 event(run, EventType.RUN_STARTED))
    return running, owner


def checkpoint(run):
    config = run.execution_config
    manifest = dict(provider=config.provider, model=config.model, retrieval=config.retrieval,
                    max_steps=run.max_steps, token_budget=config.token_budget,
                    workspace_identifier=run.workspace, system_prompt_digest=None,
                    skill_digest=None, tool_schema_digest=None, embedding_model=None,
                    reserved_output_tokens=config.reserved_output_tokens)
    return Checkpoint(
        run_id=run.run_id, through_seq=1, checkpoint_sequence=1, current_round=0,
        execution_cursor="before_model", configuration_fingerprint=configuration_fingerprint(**manifest),
        fingerprint_manifest=manifest,
        workspace_fingerprint=None, run_version=run.version, attempted_model_rounds=0,
        completed_model_rounds=0, committed_tool_count=0, max_steps=run.max_steps,
        original_task=run.task, original_system_prompt="system",
        raw_history=[{"role": "system", "content": "system"},
                     {"role": "user", "content": run.task}],
    )


def test_concurrent_saves_have_distinct_ordered_sequences(tmp_path):
    path = tmp_path / "state.db"
    with SQLiteStore(path) as store:
        run, owner = setup_run(store)
    gate = Barrier(3, timeout=10)
    results = Queue()

    def worker():
        try:
            with SQLiteStore(path, busy_timeout_ms=3000) as store:
                draft = checkpoint(run)
                gate.wait()
                saved = store.save_checkpoint(draft, run.version, owner, run.owner_epoch,
                                              allow_sensitive=True)
                results.put(saved)
        except BaseException as error:
            results.put(error)

    workers = [Thread(target=worker) for _ in range(2)]
    for worker_thread in workers:
        worker_thread.start()
    gate.wait()
    for worker_thread in workers:
        worker_thread.join(timeout=10)
        assert not worker_thread.is_alive()
    saved = [results.get(timeout=1) for _ in workers]
    assert all(isinstance(item, Checkpoint) for item in saved), saved
    assert len({item.checkpoint_sequence for item in saved}) == 2
    assert len({item.through_seq for item in saved}) == 2
    with SQLiteStore(path) as store:
        stored = store.list_checkpoints(run.run_id)
        assert [item.checkpoint_sequence for item in stored] == sorted(item.checkpoint_sequence for item in saved)
        assert all(store.get_event(store_event.event_id).run_id == run.run_id
                   for store_event in store.list_events(run.run_id)
                   if store_event.event_type == EventType.CHECKPOINT_CREATED)


def test_lease_expired_before_outer_commit_rolls_back_checkpoint(tmp_path, monkeypatch):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner = setup_run(store)
        old_events = store.list_events(run.run_id)

        class FutureDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return run.lease_until + timedelta(seconds=1)

        with pytest.raises(OwnershipConflict):
            with store.transaction():
                store.save_checkpoint(checkpoint(run), run.version, owner, run.owner_epoch,
                                      allow_sensitive=True)
                monkeypatch.setattr("devagent.memory.sqlite_store.datetime", FutureDatetime)
        assert store.get_run(run.run_id) == run
        assert store.list_events(run.run_id) == old_events
        assert store.list_checkpoints(run.run_id) == []


def test_stale_version_from_second_connection_cannot_write(tmp_path):
    from devagent.memory.store import VersionConflict

    path = tmp_path / "state.db"
    with SQLiteStore(path) as first, SQLiteStore(path) as second:
        run, owner = setup_run(first)
        stale = second.get_run(run.run_id)
        interrupted = transition_run(run, RunStatus.INTERRUPTED)
        first.transition_run_with_event(interrupted, run.version, owner, run.owner_epoch,
                                        event(run, EventType.RUN_INTERRUPTED))
        before_events = first.list_events(run.run_id)
        with pytest.raises(VersionConflict):
            second.save_checkpoint(checkpoint(stale), stale.version, owner, stale.owner_epoch,
                                   allow_sensitive=True)
        assert second.get_run(run.run_id) == interrupted
        assert second.list_events(run.run_id) == before_events
        assert second.list_checkpoints(run.run_id) == []
