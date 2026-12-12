import os
import sqlite3
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from devagent.memory.models import Run, Session
from devagent.memory.sqlite_store import SQLiteStore
from devagent.memory.store import DuplicateRecord, IntegrityViolation, RecordNotFound, VersionConflict


def make_session(**kwargs):
    return Session(**kwargs)


def make_run(session, **kwargs):
    return Run(session_id=session.session_id, task="Review 'quoted'; SELECT 中文", workspace="workspace", **kwargs)


def changed_session(session, **changes):
    return Session.model_validate({**session.model_dump(), **changes})


def test_roundtrip_reopen_relationship_and_unicode(tmp_path):
    path = tmp_path / "state" / "store.sqlite3"
    session = make_session(memory=[{"text": "private synthetic 'quoted' 中文"}])
    run = make_run(session)
    with SQLiteStore(path) as store:
        store.create_session(session)
        store.create_run(run)
        assert store.get_session(session.session_id) == session
        assert store.get_run(run.run_id) == run
        assert store.list_sessions() == [session]
        assert store.list_runs(session.session_id) == [run]
    with SQLiteStore(path) as reopened:
        assert reopened.get_session(session.session_id) == session
        assert reopened.get_run(run.run_id) == run
        assert reopened.get_run(run.run_id).created_at.utcoffset().total_seconds() == 0


def test_duplicate_foreign_key_and_missing_records(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        session = make_session()
        store.create_session(session)
        with pytest.raises(DuplicateRecord):
            store.create_session(session)
        with pytest.raises(IntegrityViolation):
            store.create_run(make_run(make_session()))
        run = make_run(session)
        store.create_run(run)
        with pytest.raises(DuplicateRecord):
            store.create_run(run)
        with pytest.raises(RecordNotFound):
            store.get_run(uuid4())
        with pytest.raises(RecordNotFound):
            store.get_session(uuid4())


def test_session_update_compare_and_swap(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        original = make_session()
        store.create_session(original)
        new = changed_session(original, version=1, updated_at=datetime.now(timezone.utc), privacy_policy="explicit")
        store.update_session(new, expected_version=0)
        assert store.get_session(original.session_id) == new
        with pytest.raises(VersionConflict):
            store.update_session(new, expected_version=0)
        assert store.get_session(original.session_id) == new


def test_transaction_commit_and_rollback_after_failure(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        first, second = make_session(), make_session()
        with store.transaction():
            store.create_session(first)
            store.create_session(second)
        assert {s.session_id for s in store.list_sessions()} == {first.session_id, second.session_id}
        rolled_back = make_session()
        with pytest.raises(DuplicateRecord):
            with store.transaction():
                store.create_session(rolled_back)
                store.create_session(first)
        with pytest.raises(RecordNotFound):
            store.get_session(rolled_back.session_id)
        store.create_session(rolled_back)
        assert store.get_session(rolled_back.session_id) == rolled_back


def test_transaction_outer_exception_rolls_back_inner_crud(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        session = make_session()
        with pytest.raises(RuntimeError, match="stop"):
            with store.transaction():
                store.create_session(session)
                raise RuntimeError("stop")
        with pytest.raises(RecordNotFound):
            store.get_session(session.session_id)


def test_file_wal_foreign_key_and_private_permissions(tmp_path):
    path = tmp_path / "state" / "store.sqlite3"
    with SQLiteStore(path):
        with sqlite3.connect(path) as check:
            assert check.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        if os.name == "posix":
            assert path.stat().st_mode & 0o077 == 0
            assert path.parent.stat().st_mode & 0o077 == 0


def test_memory_database_does_not_require_wal():
    with SQLiteStore(":memory:") as store:
        session = make_session()
        store.create_session(session)
        assert store.get_session(session.session_id) == session


def test_caught_write_failure_marks_outer_transaction_for_rollback(tmp_path):
    from devagent.memory.store import StorageError

    with SQLiteStore(tmp_path / "state.db") as store:
        existing, first = make_session(), make_session()
        store.create_session(existing)
        with pytest.raises(StorageError):
            with store.transaction():
                store.create_session(first)
                try:
                    store.create_session(existing)
                except DuplicateRecord:
                    pass
        with pytest.raises(RecordNotFound):
            store.get_session(first.session_id)


def test_closed_store_reports_error(tmp_path):
    from devagent.memory.store import StorageError

    store = SQLiteStore(tmp_path / "state.db")
    store.close()
    with pytest.raises(StorageError):
        store.list_sessions()


def test_keyboard_interrupt_rolls_back_transaction_and_connection_is_usable(tmp_path):
    session = make_session()
    with SQLiteStore(tmp_path / "state.db") as store:
        with pytest.raises(KeyboardInterrupt):
            with store.transaction():
                store.create_session(session)
                raise KeyboardInterrupt
        with pytest.raises(RecordNotFound):
            store.get_session(session.session_id)
        store.create_session(session)
        assert store.get_session(session.session_id) == session


def test_corruption_errors_do_not_include_raw_record(tmp_path):
    from devagent.memory.store import CorruptedRecord

    path = tmp_path / "state.db"
    private_marker = "sensitive-placeholder-transaction-test"
    session = make_session(privacy_policy=private_marker)
    with SQLiteStore(path) as store:
        store.create_session(session)
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA ignore_check_constraints = ON")
        connection.execute("UPDATE sessions SET version = 7 WHERE session_id = ?", (str(session.session_id),))
    with SQLiteStore(path) as store:
        with pytest.raises(CorruptedRecord) as failure:
            store.get_session(session.session_id)
        assert private_marker not in str(failure.value)


def test_nested_transactions_rejected_without_committing_outer_transaction(tmp_path):
    from devagent.memory.store import StorageError

    session = make_session()
    with SQLiteStore(tmp_path / "state.db") as store:
        with pytest.raises(StorageError):
            with store.transaction():
                store.create_session(session)
                with store.transaction():
                    pass
        with pytest.raises(RecordNotFound):
            store.get_session(session.session_id)


@pytest.mark.parametrize("path", [None, 123, "", "   "])
def test_invalid_database_path_creates_no_file(tmp_path, monkeypatch, path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises((TypeError, ValueError)):
        SQLiteStore(path)
    assert list(tmp_path.iterdir()) == []
