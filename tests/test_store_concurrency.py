"""Offline tests for SQLite's database-level CAS and ownership boundaries."""

from datetime import datetime, timedelta, timezone
from queue import Queue
from threading import Event, Thread
from uuid import uuid4

import pytest

from devagent.memory.models import ExecutionConfig, Run, RunStatus, Session
from devagent.memory.sqlite_store import SQLiteStore
from devagent.memory.store import IntegrityViolation, LockConflict, OwnershipConflict, VersionConflict
from devagent.runtime.state import (
    InvalidStateTransition,
    RecoveryAuthorization,
    RecoveryNotAuthorized,
    transition_run,
)


def _owned(store):
    session = Session()
    store.create_session(session)
    run = Run(session_id=session.session_id, task="test task", workspace="workspace")
    store.create_run(run)
    owner = uuid4()
    store.acquire_run(run.run_id, run.version, owner, datetime.now(timezone.utc) + timedelta(minutes=1))
    return store.get_run(run.run_id), owner


def _update(store, previous, destination, owner, **kwargs):
    next_run = transition_run(previous, destination)
    store.update_run(next_run, previous.version, owner, previous.owner_epoch, **kwargs)
    return store.get_run(previous.run_id)


def test_two_connections_compare_and_swap_and_refresh(tmp_path):
    path = tmp_path / "state.sqlite3"
    with SQLiteStore(path) as first, SQLiteStore(path) as second:
        original, owner = _owned(first)
        stale = second.get_run(original.run_id)
        assert stale == original
        current = _update(first, original, RunStatus.RUNNING, owner)
        assert current.version == original.version + 1
        with pytest.raises(VersionConflict):
            _update(second, stale, RunStatus.RUNNING, owner)
        assert second.get_run(original.run_id) == current
        updated = _update(second, second.get_run(original.run_id), RunStatus.WAITING_TOOL, owner)
        assert updated.version == current.version + 1
        assert first.get_run(original.run_id) == updated


def test_wrong_owner_and_old_epoch_rejected(tmp_path):
    with SQLiteStore(tmp_path / "state.sqlite3") as store:
        run, owner = _owned(store)
        candidate = transition_run(run, RunStatus.RUNNING)
        with pytest.raises(OwnershipConflict):
            store.update_run(candidate, run.version, uuid4(), run.owner_epoch)
        with pytest.raises(OwnershipConflict):
            store.update_run(candidate, run.version, owner, run.owner_epoch - 1)
        assert store.get_run(run.run_id) == run
        store.update_run(candidate, run.version, owner, run.owner_epoch)
        assert store.get_run(run.run_id).status is RunStatus.RUNNING


def test_expired_lease_does_not_allow_another_owner_to_take_over(tmp_path, monkeypatch):
    path = tmp_path / "state.sqlite3"
    with SQLiteStore(path) as first, SQLiteStore(path) as second:
        session = Session()
        first.create_session(session)
        run = Run(session_id=session.session_id, task="test task", workspace="workspace")
        first.create_run(run)
        owner = uuid4()
        first.acquire_run(run.run_id, run.version, owner, datetime.now(timezone.utc) + timedelta(minutes=1))
        owned = first.get_run(run.run_id)

        class FutureDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return owned.lease_until + timedelta(seconds=1)

        monkeypatch.setattr("devagent.memory.sqlite_store.datetime", FutureDatetime)
        with pytest.raises(OwnershipConflict):
            second.acquire_run(run.run_id, owned.version, uuid4(), datetime.now(timezone.utc) + timedelta(minutes=1))
        with pytest.raises(OwnershipConflict):
            first.update_run(transition_run(owned, RunStatus.RUNNING), owned.version, owner, owned.owner_epoch)
        assert first.get_run(run.run_id) == owned


@pytest.mark.parametrize("terminal", [RunStatus.COMPLETED, RunStatus.FAILED])
def test_terminal_state_cannot_be_reactivated_through_store(tmp_path, terminal):
    with SQLiteStore(tmp_path / "state.sqlite3") as store:
        run, owner = _owned(store)
        running = _update(store, run, RunStatus.RUNNING, owner)
        done = _update(store, running, terminal, owner)
        forged = done.model_copy(update={"status": RunStatus.RUNNING, "version": done.version + 1})
        with pytest.raises(InvalidStateTransition):
            store.update_run(forged, done.version, owner, done.owner_epoch)
        assert store.get_run(done.run_id) == done


def test_store_requires_matching_recovery_attestations(tmp_path):
    with SQLiteStore(tmp_path / "state.sqlite3") as store:
        run, owner = _owned(store)
        running = _update(store, run, RunStatus.RUNNING, owner)
        interrupted = _update(store, running, RunStatus.INTERRUPTED, owner)
        forged = interrupted.model_copy(update={
            "status": RunStatus.RUNNING,
            "version": interrupted.version + 1,
        })
        with pytest.raises(RecoveryNotAuthorized):
            store.update_run(forged, interrupted.version, owner, interrupted.owner_epoch)
        assert store.get_run(run.run_id) == interrupted
        synthetic = RecoveryAuthorization(
            run_id=run.run_id,
            run_version=interrupted.version,
            executor_quiescence="test-executor-check",
            external_operations_quiescence="test-external-check",
            exclusive_ownership="test-ownership-check",
            workspace_and_config="test-configuration-check",
            checkpoint_integrity="test-checkpoint-check",
            uncertain_side_effects="test-side-effects-check",
        )
        store.update_run(forged, interrupted.version, owner, interrupted.owner_epoch, recovery=synthetic)
        assert store.get_run(run.run_id).status is RunStatus.RUNNING


@pytest.mark.parametrize("changes", [
    {"task": "different task"},
    {"execution_config": ExecutionConfig(model="different-model")},
    {"owner_id": uuid4()},
    {"owner_epoch": 999},
])
def test_generic_update_cannot_change_policy_or_ownership(tmp_path, changes):
    with SQLiteStore(tmp_path / "state.sqlite3") as store:
        run, owner = _owned(store)
        candidate = transition_run(run, RunStatus.RUNNING).model_copy(update=changes)
        with pytest.raises((ValueError, IntegrityViolation, OwnershipConflict)):
            store.update_run(candidate, run.version, owner, run.owner_epoch)
        assert store.get_run(run.run_id) == run


def test_real_write_lock_is_bounded_and_connection_recovers(tmp_path):
    path = tmp_path / "state.sqlite3"
    ready, begin, done = Event(), Event(), Event()
    outcomes = Queue()
    with SQLiteStore(path) as first:
        def competitor():
            try:
                with SQLiteStore(path, busy_timeout_ms=100) as second:
                    ready.set()
                    if not begin.wait(timeout=5):
                        raise AssertionError("writer was not started")
                    try:
                        second.create_session(Session())
                    except LockConflict:
                        outcomes.put("locked")
                    else:
                        outcomes.put("unexpected-success")
                    done.set()
                    if not released.wait(timeout=5):
                        raise AssertionError("lock was not released")
                    second.create_session(Session())
                    outcomes.put("recovered")
            except BaseException as error:
                outcomes.put(error)
                ready.set()
                done.set()

        released = Event()
        thread = Thread(target=competitor)
        thread.start()
        try:
            assert ready.wait(timeout=5)
            with first.transaction():
                begin.set()
                assert done.wait(timeout=5)
                assert outcomes.get_nowait() == "locked"
        finally:
            released.set()
            thread.join(timeout=5)
        assert not thread.is_alive()
        assert outcomes.get_nowait() == "recovered"
