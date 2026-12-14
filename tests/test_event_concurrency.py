"""Concurrent event writes against real, separate SQLite connections."""
from datetime import datetime, timedelta, timezone
from queue import Queue
from threading import Barrier, Thread
from uuid import uuid4

import pytest

from devagent.memory.models import EventType, ExecutionEvent, Run, RunStatus, Session
from devagent.memory.sqlite_store import SQLiteStore
from devagent.memory.store import OwnershipConflict, VersionConflict
from devagent.runtime.state import transition_run


def make_event(run_id, kind, **kwargs):
    return ExecutionEvent(run_id=run_id, seq=1, event_type=kind, **kwargs)


def setup_running(store):
    session = Session()
    store.create_session(session)
    run = Run(session_id=session.session_id, task="sample", workspace="workspace")
    store.create_run_with_event(run, make_event(run.run_id, EventType.RUN_CREATED))
    owner = uuid4()
    owned = store.acquire_run(run.run_id, 0, owner, datetime.now(timezone.utc) + timedelta(minutes=3))
    running, _ = store.transition_run_with_event(transition_run(owned, RunStatus.RUNNING), owned.version,
                                                 owner, owned.owner_epoch,
                                                 make_event(run.run_id, EventType.RUN_STARTED))
    return running, owner


def test_concurrent_appends_use_unique_ordered_run_sequences(tmp_path):
    path = tmp_path / "state.db"
    with SQLiteStore(path) as store:
        run, owner = setup_running(store)
    ready = Barrier(3, timeout=10)
    outcomes = Queue()
    def worker():
        try:
            with SQLiteStore(path, busy_timeout_ms=3000) as store:
                ready.wait()
                item = make_event(run.run_id, EventType.MODEL_STARTED, round_number=1)
                outcomes.put(store.append_event(item, owner, run.owner_epoch))
        except BaseException as error:
            outcomes.put(error)
    threads = [Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    ready.wait()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    results = [outcomes.get(timeout=1) for _ in threads]
    assert all(isinstance(result, ExecutionEvent) for result in results), results
    assert {result.seq for result in results} == {3, 4}
    with SQLiteStore(path) as store:
        assert [item.seq for item in store.list_events(run.run_id)] == [1, 2, 3, 4]


def test_stale_version_and_wrong_owner_epoch_leave_no_orphan(tmp_path):
    path = tmp_path / "state.db"
    with SQLiteStore(path) as first, SQLiteStore(path) as second:
        run, owner = setup_running(first)
        stale = second.get_run(run.run_id)
        pending = transition_run(run, RunStatus.INTERRUPTED)
        first.transition_run_with_event(pending, run.version, owner, run.owner_epoch,
                                        make_event(run.run_id, EventType.RUN_INTERRUPTED))
        stale_event = make_event(run.run_id, EventType.RUN_INTERRUPTED)
        with pytest.raises(VersionConflict):
            second.transition_run_with_event(transition_run(stale, RunStatus.INTERRUPTED),
                                             stale.version, owner, stale.owner_epoch, stale_event)
        assert len(first.list_events(run.run_id)) == 3
    with SQLiteStore(tmp_path / "other.db") as store:
        run, owner = setup_running(store)
        for bad_owner, bad_epoch in ((uuid4(), run.owner_epoch), (owner, run.owner_epoch - 1)):
            with pytest.raises(OwnershipConflict):
                store.append_event(make_event(run.run_id, EventType.MODEL_STARTED, round_number=1),
                                   bad_owner, bad_epoch)
        assert len(store.list_events(run.run_id)) == 2
        accepted = store.append_event(make_event(run.run_id, EventType.MODEL_STARTED, round_number=1),
                                      owner, run.owner_epoch)
        assert accepted.seq == 3


def test_expired_lease_cannot_append_or_take_over(tmp_path, monkeypatch):
    path = tmp_path / "state.db"
    with SQLiteStore(path) as first, SQLiteStore(path) as second:
        run, owner = setup_running(first)
        class FutureDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return run.lease_until + timedelta(seconds=1)
        monkeypatch.setattr("devagent.memory.sqlite_store.datetime", FutureDatetime)
        with pytest.raises(OwnershipConflict):
            first.append_event(make_event(run.run_id, EventType.MODEL_STARTED, round_number=1),
                               owner, run.owner_epoch)
        with pytest.raises(OwnershipConflict):
            second.acquire_run(run.run_id, run.version, uuid4(), datetime.now(timezone.utc) + timedelta(minutes=1))
        assert len(first.list_events(run.run_id)) == 2


def test_lease_expiring_during_append_rolls_back(tmp_path, monkeypatch):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner = setup_running(store)
        original_insert = store._insert_event

        class FutureDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return run.lease_until + timedelta(seconds=1)

        def expire_then_insert(item):
            monkeypatch.setattr("devagent.memory.sqlite_store.datetime", FutureDatetime)
            return original_insert(item)

        monkeypatch.setattr(store, "_insert_event", expire_then_insert)
        with pytest.raises(OwnershipConflict):
            store.append_event(make_event(run.run_id, EventType.MODEL_STARTED, round_number=1),
                               owner, run.owner_epoch)
        assert len(store.list_events(run.run_id)) == 2


def test_lease_expiring_before_outer_commit_rolls_back(tmp_path, monkeypatch):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner = setup_running(store)
        original_events = store.list_events(run.run_id)

        class FutureDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return run.lease_until + timedelta(seconds=1)

        with pytest.raises(OwnershipConflict):
            with store.transaction():
                store.append_event(make_event(run.run_id, EventType.MODEL_STARTED, round_number=1),
                                   owner, run.owner_epoch)
                monkeypatch.setattr("devagent.memory.sqlite_store.datetime", FutureDatetime)

        assert store.get_run(run.run_id) == run
        assert store.list_events(run.run_id) == original_events
