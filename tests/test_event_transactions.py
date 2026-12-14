"""Atomic run and event transactions, using local temporary SQLite stores."""
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from devagent.memory.models import EventType, ExecutionEvent, Run, RunStatus, Session
from devagent.memory.sqlite_store import SQLiteStore
from devagent.memory.store import IntegrityViolation, RecordNotFound, StorageError, VersionConflict
from devagent.runtime.state import transition_run


def event(run_id, kind, **kwargs):
    return ExecutionEvent(run_id=run_id, seq=1, event_type=kind, **kwargs)


def initial(store):
    session = Session()
    store.create_session(session)
    run = Run(session_id=session.session_id, task="sample", workspace="workspace")
    created = store.create_run_with_event(run, event(run.run_id, EventType.RUN_CREATED))
    owner = uuid4()
    owned = store.acquire_run(run.run_id, 0, owner, datetime.now(timezone.utc) + timedelta(minutes=3))
    return owned, owner, created


def test_create_run_and_event_are_committed_together(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        session = Session()
        store.create_session(session)
        run = Run(session_id=session.session_id, task="sample", workspace="workspace")
        inserted = store.create_run_with_event(run, event(run.run_id, EventType.RUN_CREATED))
        assert store.get_run(run.run_id) == run
        assert inserted.seq == 1
        assert store.list_events(run.run_id) == [inserted]


def test_injected_event_insert_failure_rolls_back_run_creation(tmp_path, monkeypatch):
    with SQLiteStore(tmp_path / "state.db") as store:
        session = Session()
        store.create_session(session)
        run = Run(session_id=session.session_id, task="sample", workspace="workspace")
        original = store._execute
        def fail_insert(sql, values=()):
            if "INSERT INTO execution_events" in sql:
                raise IntegrityViolation("injected failure")
            return original(sql, values)
        monkeypatch.setattr(store, "_execute", fail_insert)
        with pytest.raises(IntegrityViolation):
            store.create_run_with_event(run, event(run.run_id, EventType.RUN_CREATED))
        with pytest.raises(RecordNotFound):
            store.get_run(run.run_id)
        assert store.list_runs(session.session_id) == []


def test_transition_and_event_atomic_with_single_version_increment(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, created = initial(store)
        next_run = transition_run(run, RunStatus.RUNNING)
        updated, started = store.transition_run_with_event(next_run, run.version, owner, run.owner_epoch,
                                                          event(run.run_id, EventType.RUN_STARTED))
        assert updated.version == run.version + 1
        assert store.get_run(run.run_id) == updated
        assert store.list_events(run.run_id) == [created, started]
        assert started.seq == 2


def test_event_insert_failure_rolls_back_updated_run_and_sequence(tmp_path, monkeypatch):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, created = initial(store)
        candidate = transition_run(run, RunStatus.RUNNING)
        start = event(run.run_id, EventType.RUN_STARTED)
        original = store._execute
        def fail_insert(sql, values=()):
            if "INSERT INTO execution_events" in sql:
                raise IntegrityViolation("injected failure")
            return original(sql, values)
        monkeypatch.setattr(store, "_execute", fail_insert)
        with pytest.raises(IntegrityViolation):
            store.transition_run_with_event(candidate, run.version, owner, run.owner_epoch, start)
        assert store.get_run(run.run_id) == run
        assert store.list_events(run.run_id) == [created]
        monkeypatch.setattr(store, "_execute", original)
        updated, inserted = store.transition_run_with_event(candidate, run.version, owner, run.owner_epoch, start)
        assert updated.version == run.version + 1
        assert inserted.seq == 2


def test_stale_update_cannot_leave_event(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, created = initial(store)
        candidate = transition_run(run, RunStatus.RUNNING)
        store.transition_run_with_event(candidate, run.version, owner, run.owner_epoch,
                                        event(run.run_id, EventType.RUN_STARTED))
        with pytest.raises(VersionConflict):
            store.transition_run_with_event(candidate, run.version, owner, run.owner_epoch,
                                            event(run.run_id, EventType.RUN_STARTED))
        assert len(store.list_events(run.run_id)) == 2


def test_outer_rollback_and_caught_write_failure_are_atomic(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, created = initial(store)
        candidate = transition_run(run, RunStatus.RUNNING)
        with pytest.raises(RuntimeError):
            with store.transaction():
                store.transition_run_with_event(candidate, run.version, owner, run.owner_epoch,
                                                event(run.run_id, EventType.RUN_STARTED))
                raise RuntimeError("rollback")
        assert store.get_run(run.run_id) == run
        assert store.list_events(run.run_id) == [created]
        with pytest.raises(StorageError):
            with store.transaction():
                store.transition_run_with_event(candidate, run.version, owner, run.owner_epoch,
                                                event(run.run_id, EventType.RUN_STARTED))
                try:
                    store.append_event(event(run.run_id, EventType.MODEL_STARTED, round_number=1),
                                       uuid4(), run.owner_epoch)
                except StorageError:
                    pass
        assert store.get_run(run.run_id) == run
        assert store.list_events(run.run_id) == [created]
