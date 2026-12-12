import sqlite3
import subprocess
import sys

import pytest

from devagent.memory.models import Session
from devagent.memory.sqlite_store import SQLiteStore
from devagent.memory.store import CorruptedRecord, StorageError, UnsupportedSchemaVersion


def test_schema_tables_indexes_version_and_reopen(tmp_path):
    path = tmp_path / "state.db"
    session = Session()
    with SQLiteStore(path) as store:
        store.create_session(session)
    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
        objects = connection.execute("SELECT type, name FROM sqlite_master").fetchall()
        assert {"sessions", "runs", "execution_events", "checkpoints"} <= {name for typ, name in objects if typ == "table"}
        indexes = [name for typ, name in objects if typ == "index"]
        assert len(indexes) >= 4
        for table in ("runs", "execution_events", "checkpoints"):
            assert connection.execute(f"PRAGMA foreign_key_list({table})").fetchall()
    with SQLiteStore(path) as store:
        assert store.get_session(session.session_id) == session


def test_future_schema_version_is_rejected_without_downgrade(tmp_path):
    path = tmp_path / "future.db"
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA user_version = 999")
    with pytest.raises(UnsupportedSchemaVersion):
        SQLiteStore(path)
    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 999


def test_unrecognized_nonempty_database_not_initialized(tmp_path):
    path = tmp_path / "unknown.db"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE original (value TEXT)")
        connection.execute("INSERT INTO original VALUES (?)", ("keep",))
    with pytest.raises(StorageError):
        SQLiteStore(path)
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT value FROM original").fetchone() == ("keep",)
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 0


def test_corrupt_database_rejected_without_overwrite(tmp_path):
    path = tmp_path / "corrupt.db"
    data = b"not a sqlite database"
    path.write_bytes(data)
    with pytest.raises(StorageError):
        SQLiteStore(path)
    assert path.read_bytes() == data


def test_import_does_not_create_database_files(tmp_path):
    subprocess.run([sys.executable, "-c", "import devagent.memory.sqlite_store"], cwd=tmp_path,
                   check=True, capture_output=True, text=True)
    assert list(tmp_path.iterdir()) == []


def test_corrupt_model_data_refused_on_read(tmp_path):
    path = tmp_path / "state.db"
    session = Session()
    with SQLiteStore(path) as store:
        store.create_session(session)
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA ignore_check_constraints = ON")
        connection.execute("UPDATE sessions SET data = json_set(data, '$.privacy_policy', '') WHERE session_id = ?", (str(session.session_id),))
    with SQLiteStore(path) as store:
        with pytest.raises(CorruptedRecord):
            store.get_session(session.session_id)


def test_mismatched_index_column_and_json_refused_on_read(tmp_path):
    path = tmp_path / "state.db"
    session = Session()
    with SQLiteStore(path) as store:
        store.create_session(session)
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA ignore_check_constraints = ON")
        connection.execute("UPDATE sessions SET version = 2 WHERE session_id = ?", (str(session.session_id),))
    with SQLiteStore(path) as store:
        with pytest.raises(CorruptedRecord):
            store.get_session(session.session_id)


def test_event_and_checkpoint_database_constraints(tmp_path):
    from uuid import uuid4
    from devagent.memory.models import Checkpoint, EventType, ExecutionEvent, Run

    path = tmp_path / "state.db"
    session = Session()
    run = Run(session_id=session.session_id, task="sample", workspace="workspace")
    with SQLiteStore(path) as store:
        store.create_session(session)
        store.create_run(run)
    orphan = ExecutionEvent(run_id=uuid4(), seq=1, event_type=EventType.RUN_CREATED)
    event = ExecutionEvent(run_id=run.run_id, seq=1, event_type=EventType.RUN_CREATED)
    duplicate = ExecutionEvent(run_id=run.run_id, seq=1, event_type=EventType.RUN_CREATED)
    checkpoint = Checkpoint(run_id=uuid4(), through_seq=1, current_round=0,
                            execution_cursor="initial", configuration_fingerprint="sample")
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("INSERT INTO execution_events VALUES (?, ?, ?, ?)",
                               (str(orphan.event_id), str(orphan.run_id), orphan.seq, orphan.to_json()))
        connection.execute("INSERT INTO execution_events VALUES (?, ?, ?, ?)",
                           (str(event.event_id), str(event.run_id), event.seq, event.to_json()))
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("INSERT INTO execution_events VALUES (?, ?, ?, ?)",
                               (str(duplicate.event_id), str(duplicate.run_id), duplicate.seq, duplicate.to_json()))
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("INSERT INTO checkpoints VALUES (?, ?, ?, ?)",
                               (str(checkpoint.checkpoint_id), str(checkpoint.run_id), checkpoint.through_seq, checkpoint.to_json()))
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("UPDATE runs SET status = 'BOGUS' WHERE run_id = ?", (str(run.run_id),))
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("UPDATE runs SET attempted = max_steps + 1 WHERE run_id = ?", (str(run.run_id),))


def test_future_schema_does_not_change_journal_mode(tmp_path):
    path = tmp_path / "future.db"
    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        connection.execute("CREATE TABLE original (value TEXT)")
        connection.execute("INSERT INTO original VALUES ('preserve')")
        connection.execute("PRAGMA user_version = 999")
    with pytest.raises(UnsupportedSchemaVersion):
        SQLiteStore(path)
    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 999
        assert connection.execute("SELECT value FROM original").fetchone() == ("preserve",)


def test_missing_json_identifiers_fail_sql_constraints(tmp_path):
    from uuid import uuid4
    from devagent.memory.models import Run

    path = tmp_path / "state.db"
    session = Session()
    run = Run(session_id=session.session_id, task="sample", workspace="workspace")
    with SQLiteStore(path) as store:
        store.create_session(session)
        store.create_run(run)
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("INSERT INTO sessions VALUES (?, ?, ?)", (str(uuid4()), 0, "{}"))
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("INSERT INTO execution_events VALUES (?, ?, ?, ?)", (str(uuid4()), str(run.run_id), 1, "{}"))
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("INSERT INTO checkpoints VALUES (?, ?, ?, ?)", (str(uuid4()), str(run.run_id), 1, "{}"))


def test_current_version_missing_table_is_rejected_without_reinitialization(tmp_path):
    path = tmp_path / "broken-schema.db"
    session = Session()
    with SQLiteStore(path) as store:
        store.create_session(session)
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TABLE checkpoints")
    with pytest.raises(CorruptedRecord):
        SQLiteStore(path)
    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
        assert connection.execute("SELECT count(*) FROM sessions").fetchone() == (1,)
        assert connection.execute("SELECT count(*) FROM sqlite_master WHERE name='checkpoints'").fetchone() == (0,)
