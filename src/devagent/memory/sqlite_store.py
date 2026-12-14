"""Local sqlite implementation; never a lock on external operations."""
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
import json
import os
from pathlib import Path
import sqlite3
from uuid import UUID, uuid4
from typing import TYPE_CHECKING

from devagent.memory.models import ExecutionConfig

if TYPE_CHECKING:
    from devagent.memory.recovery_takeover import TakeoverApproval
from pydantic import ValidationError

from devagent.memory.models import Checkpoint, EventType, ExecutionEvent, Run, RunStatus, Session
from devagent.memory.event_lifecycle import validate_event
from devagent.memory.store import (
    CorruptedRecord,
    DuplicateRecord,
    IntegrityViolation,
    InvalidEvent,
    LockConflict,
    OwnershipConflict,
    RecordNotFound,
    StorageError,
    UnsupportedSchemaVersion,
    VersionConflict,
)
from devagent.runtime.state import RecoveryAuthorization, transition_run

SCHEMA_VERSION = 1


def _atomic_write(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._write():
            try:
                return method(self, *args, **kwargs)
            except ValidationError:
                raise IntegrityViolation("Invalid model data") from None
    return wrapped

_TABLES = (
    """CREATE TABLE sessions (
        session_id TEXT PRIMARY KEY NOT NULL,
        version INTEGER NOT NULL CHECK(version >= 0),
        data TEXT NOT NULL CHECK(json_valid(data)
            AND json_extract(data,'$.session_id') IS session_id
            AND json_extract(data,'$.version') IS version)
    )""",
    """CREATE TABLE runs (
        run_id TEXT PRIMARY KEY NOT NULL,
        session_id TEXT NOT NULL REFERENCES sessions(session_id),
        status TEXT NOT NULL CHECK(status IN
            ('PENDING','RUNNING','WAITING_TOOL','COMPLETED','FAILED','INTERRUPTED')),
        version INTEGER NOT NULL CHECK(version >= 0),
        owner_id TEXT,
        owner_epoch INTEGER NOT NULL CHECK(owner_epoch >= 0),
        max_steps INTEGER NOT NULL CHECK(max_steps > 0),
        attempted INTEGER NOT NULL CHECK(attempted >= 0 AND attempted <= max_steps),
        completed INTEGER NOT NULL CHECK(completed >= 0 AND completed <= attempted),
        data TEXT NOT NULL CHECK(json_valid(data)
            AND json_extract(data,'$.run_id') IS run_id
            AND json_extract(data,'$.session_id') IS session_id
            AND json_extract(data,'$.status') IS status
            AND json_extract(data,'$.version') IS version
            AND json_extract(data,'$.owner_id') IS owner_id
            AND json_extract(data,'$.owner_epoch') IS owner_epoch
            AND json_extract(data,'$.max_steps') IS max_steps
            AND json_extract(data,'$.attempted_model_rounds') IS attempted
            AND json_extract(data,'$.completed_model_rounds') IS completed)
    )""",
    """CREATE TABLE execution_events (
        event_id TEXT PRIMARY KEY NOT NULL,
        run_id TEXT NOT NULL REFERENCES runs(run_id),
        seq INTEGER NOT NULL CHECK(seq > 0),
        data TEXT NOT NULL CHECK(json_valid(data)
            AND json_extract(data,'$.event_id') IS event_id
            AND json_extract(data,'$.run_id') IS run_id
            AND json_extract(data,'$.seq') IS seq),
        UNIQUE(run_id, seq)
    )""",
    """CREATE TABLE checkpoints (
        checkpoint_id TEXT PRIMARY KEY NOT NULL,
        run_id TEXT NOT NULL REFERENCES runs(run_id),
        through_seq INTEGER NOT NULL CHECK(through_seq > 0),
        data TEXT NOT NULL CHECK(json_valid(data)
            AND json_extract(data,'$.checkpoint_id') IS checkpoint_id
            AND json_extract(data,'$.run_id') IS run_id
            AND json_extract(data,'$.through_seq') IS through_seq),
        UNIQUE(run_id, through_seq)
    )""",
)
_INDEXES = (
    "CREATE INDEX idx_runs_session ON runs(session_id)",
    "CREATE INDEX idx_runs_status ON runs(status)",
    "CREATE INDEX idx_events_run_seq ON execution_events(run_id, seq)",
    "CREATE INDEX idx_checkpoints_run_seq ON checkpoints(run_id, through_seq)",
)


class SQLiteStore:
    """One connection, used only by the thread that created it."""
    def __init__(self, path: str | Path, *, busy_timeout_ms: int = 1000):
        if type(busy_timeout_ms) is not int or not 0 <= busy_timeout_ms <= 60000:
            raise ValueError("busy timeout must be between 0 and 60000 milliseconds")
        if not isinstance(path, (str, Path)):
            raise TypeError("database path must be a string or Path")
        self._connection = None
        self._in_transaction = False
        self._failed = False
        self._event_guards: set[tuple[UUID, UUID, int]] = set()
        self._created_guards: set[UUID] = set()
        name = str(path)
        if not name.strip():
            raise ValueError("database path required")
        try:
            if name != ":memory:":
                target = Path(name)
                target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                if not target.exists():
                    fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                    os.close(fd)
            self._connection = sqlite3.connect(name, timeout=busy_timeout_ms / 1000, isolation_level=None)
            self._connection.execute(f"PRAGMA busy_timeout = {busy_timeout_ms}")
            self._connection.execute("PRAGMA foreign_keys = ON")
            if self._connection.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
                raise StorageError("Foreign key enforcement unavailable")
            self._connection.execute("PRAGMA synchronous = FULL")
            self._initialize()
            if name != ":memory:":
                mode = self._connection.execute("PRAGMA journal_mode = WAL").fetchone()[0]
                if mode.lower() != "wal":
                    raise StorageError("WAL unavailable")
        except Exception as exc:
            if self._connection is not None:
                self._connection.close()
                self._connection = None
            if isinstance(exc, StorageError):
                raise
            raise StorageError("Unable to open database") from None

    def _initialize(self):
        with self.transaction():
            version = self._connection.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise UnsupportedSchemaVersion("Unsupported database schema version")
            objects = self._connection.execute(
                "SELECT name FROM sqlite_master WHERE type IN "
                "('table','index','trigger','view') AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
            if version == 0:
                if objects:
                    raise CorruptedRecord("Unrecognized database schema")
                for sql in (*_TABLES, *_INDEXES):
                    self._connection.execute(sql)
                self._connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            elif version != SCHEMA_VERSION:
                raise UnsupportedSchemaVersion("Unsupported database schema version")
            else:
                expected = {sql.split()[2]: " ".join(sql.split()) for sql in (*_TABLES, *_INDEXES)}
                rows = self._connection.execute(
                    "SELECT name, sql FROM sqlite_master "
                    "WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%'"
                )
                actual = {name: " ".join(sql.split()) for name, sql in rows}
                if expected != actual:
                    raise CorruptedRecord("Database schema does not match supported version")

    @contextmanager
    def transaction(self):
        if self._connection is None:
            raise StorageError("Store is closed")
        if self._in_transaction:
            raise StorageError("Nested transactions are not supported")
        try:
            self._connection.execute("BEGIN IMMEDIATE")
            self._in_transaction = True
            self._failed = False
            self._event_guards.clear()
            self._created_guards.clear()
            yield self
            if self._failed:
                raise StorageError("Transaction was marked for rollback")
            for run_id, owner_id, epoch in self._event_guards:
                current = self.get_run(run_id)
                self._check_owner(current, owner_id, epoch)
                self._require_status_consistent(current)
            for run_id in self._created_guards:
                self._require_status_consistent(self.get_run(run_id))
            self._connection.execute("COMMIT")
        except BaseException as exc:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
            if isinstance(exc, sqlite3.OperationalError):
                if (getattr(exc, "sqlite_errorcode", 0) & 0xff) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                    raise LockConflict("Database is busy") from None
                raise StorageError("Database operation failed") from None
            raise
        finally:
            self._in_transaction = False
            self._failed = False
            self._event_guards.clear()
            self._created_guards.clear()

    @contextmanager
    def _write(self):
        if self._in_transaction:
            try:
                yield
            except BaseException:
                self._failed = True
                raise
        else:
            with self.transaction():
                yield

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self._connection is not None:
            if self._in_transaction:
                raise StorageError("Cannot close an active transaction")
            self._connection.close()
            self._connection = None

    def _execute(self, sql, values=()):
        if self._connection is None:
            raise StorageError("Store is closed")
        try:
            return self._connection.execute(sql, values)
        except sqlite3.IntegrityError as error:
            if getattr(error, "sqlite_errorcode", None) in (sqlite3.SQLITE_CONSTRAINT_PRIMARYKEY, sqlite3.SQLITE_CONSTRAINT_UNIQUE):
                raise DuplicateRecord("Record already exists") from None
            raise IntegrityViolation("Database integrity constraint failed") from None
        except sqlite3.OperationalError as error:
            if (getattr(error, "sqlite_errorcode", 0) & 0xff) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise LockConflict("Database is busy") from None
            raise StorageError("Database operation failed") from None
        except sqlite3.DatabaseError:
            raise StorageError("Database operation failed") from None

    def _decode(self, row, cls):
        if row is None:
            raise RecordNotFound("Record not found")
        try:
            model = cls.from_json(row[-1])
            if cls is Session and (str(model.session_id), model.version) != row[:2]:
                raise ValueError
            if cls is Run and self._run_columns(model)[:-1] != row[:-1]:
                raise ValueError
            return model
        except Exception:
            raise CorruptedRecord("Stored record is invalid or inconsistent") from None

    @staticmethod
    def _run_columns(run):
        return (str(run.run_id), str(run.session_id), run.status.value, run.version,
                str(run.owner_id) if run.owner_id else None, run.owner_epoch, run.max_steps,
                run.attempted_model_rounds, run.completed_model_rounds, run.to_json())

    @_atomic_write
    def create_session(self, session: Session) -> None:
        if not isinstance(session, Session):
            raise TypeError("session must be Session")
        self._execute(
            "INSERT INTO sessions VALUES (?, ?, ?)",
            (str(session.session_id), session.version, session.to_json()),
        )

    def get_session(self, session_id: UUID) -> Session:
        row = self._execute(
            "SELECT session_id, version, data FROM sessions WHERE session_id = ?",
            (str(session_id),),
        ).fetchone()
        return self._decode(row, Session)

    def list_sessions(self) -> list[Session]:
        rows = self._execute("SELECT session_id, version, data FROM sessions ORDER BY session_id")
        return [self._decode(row, Session) for row in rows]

    @_atomic_write
    def update_session(self, session: Session, expected_version: int) -> Session:
        if type(expected_version) is not int or expected_version < 0 or session.version != expected_version + 1:
            raise ValueError("Invalid expected or target version")
        old = self.get_session(session.session_id)
        if old.version != expected_version:
            raise VersionConflict("Session version conflict")
        if old.created_at != session.created_at or session.updated_at < old.updated_at:
            raise ValueError("Invalid session metadata")
        cursor = self._execute(
            "UPDATE sessions SET version = ?, data = ? WHERE session_id = ? AND version = ?",
            (session.version, session.to_json(), str(session.session_id), expected_version),
        )
        if cursor.rowcount != 1:
            raise VersionConflict("Session version conflict")
        return session

    @_atomic_write
    def create_run(self, run: Run) -> None:
        if not isinstance(run, Run):
            raise TypeError("run must be Run")
        if (run.status != RunStatus.PENDING or run.version != 0 or run.owner_id is not None
                or run.owner_epoch != 0 or run.lease_until is not None
                or run.attempted_model_rounds or run.completed_model_rounds
                or run.committed_tool_results):
            raise ValueError("Run must be in its initial unowned state")
        self._execute("INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", self._run_columns(run))

    def get_run(self, run_id: UUID) -> Run:
        row = self._execute(
            "SELECT run_id, session_id, status, version, owner_id, owner_epoch, "
            "max_steps, attempted, completed, data FROM runs WHERE run_id = ?",
            (str(run_id),),
        ).fetchone()
        return self._decode(row, Run)

    def list_runs(self, session_id: UUID) -> list[Run]:
        self.get_session(session_id)
        rows = self._execute(
            "SELECT run_id, session_id, status, version, owner_id, owner_epoch, "
            "max_steps, attempted, completed, data FROM runs "
            "WHERE session_id = ? ORDER BY run_id", (str(session_id),),
        )
        return [self._decode(row, Run) for row in rows]

    @_atomic_write
    def acquire_run(self, run_id: UUID, expected_version: int, owner_id: UUID, lease_until: datetime) -> Run:
        if not isinstance(owner_id, UUID) or owner_id.int == 0 or type(expected_version) is not int or expected_version < 0:
            raise ValueError("Invalid ownership request")
        old = self.get_run(run_id)
        if old.version != expected_version:
            raise VersionConflict("Run version conflict")
        if old.owner_id is not None or old.owner_epoch != 0 or old.status != RunStatus.PENDING:
            raise OwnershipConflict("Run ownership unavailable")
        now = datetime.now(timezone.utc)
        if (not isinstance(lease_until, datetime) or lease_until.tzinfo is None
                or lease_until.utcoffset() != timezone.utc.utcoffset(None) or lease_until <= now):
            raise ValueError("Lease must expire in the future in UTC")
        new = Run.model_validate({
            **old.model_dump(), "owner_id": owner_id, "owner_epoch": 1,
            "lease_until": lease_until, "version": old.version + 1,
            "updated_at": max(now, old.updated_at),
        })
        cursor = self._execute(
            "UPDATE runs SET version=?, owner_id=?, owner_epoch=?, data=? "
            "WHERE run_id=? AND version=? AND owner_id IS NULL "
            "AND owner_epoch=0 AND status='PENDING'",
            (new.version, str(owner_id), 1, new.to_json(), str(run_id), expected_version),
        )
        if cursor.rowcount != 1:
            raise OwnershipConflict("Run ownership unavailable")
        return new

    def check_run_fence(
        self,
        run_id: UUID,
        expected_version: int,
        owner_id: UUID,
        owner_epoch: int,
    ) -> Run:
        """check current ownership without authorizing external effects."""

        if (
            not isinstance(run_id, UUID)
            or run_id.int == 0
            or not isinstance(owner_id, UUID)
            or owner_id.int == 0
            or type(expected_version) is not int
            or expected_version < 0
            or type(owner_epoch) is not int
            or owner_epoch < 0
        ):
            raise ValueError("Invalid execution fence")

        current = self.get_run(run_id)

        if current.version != expected_version:
            raise VersionConflict(
                "Run version conflict"
            )

        self._check_owner(
            current,
            owner_id,
            owner_epoch,
        )

        if current.status not in {
            RunStatus.PENDING,
            RunStatus.RUNNING,
            RunStatus.WAITING_TOOL,
        }:
            raise OwnershipConflict(
                "Run is not in an executable state"
            )

        return current

    @_atomic_write
    def renew_run_lease(
        self,
        run_id: UUID,
        expected_version: int,
        owner_id: UUID,
        owner_epoch: int,
        lease_until: datetime,
        *,
        allow_sensitive: bool = False,
    ) -> tuple[Run, Checkpoint]:
        """renew ownership and refresh its checkpoint atomically."""

        if allow_sensitive is not True:
            raise IntegrityViolation(
                "Explicit checkpoint persistence authorization required"
            )

        old = self.check_run_fence(
            run_id,
            expected_version,
            owner_id,
            owner_epoch,
        )

        # validate the requested lease
        if (
            not isinstance(lease_until, datetime)
            or lease_until.tzinfo is None
            or lease_until.utcoffset()
            != timezone.utc.utcoffset(None)
        ):
            raise ValueError(
                "Lease must use UTC"
            )

        if lease_until <= old.lease_until:
            raise ValueError(
                "New lease must extend the current lease"
            )

        # require a complete checkpoint at the current event boundary
        checkpoint = self.latest_checkpoint(run_id)

        if checkpoint is None:
            raise IntegrityViolation(
                "Lease renewal requires a checkpoint"
            )

        latest = self.latest_event(run_id)

        if (
            latest is None
            or latest.seq != checkpoint.through_seq
        ):
            raise IntegrityViolation(
                "Lease renewal requires current event history"
            )

        if (
            checkpoint.run_version != old.version
            or checkpoint.run_status != old.status
            or checkpoint.max_steps != old.max_steps
            or checkpoint.attempted_model_rounds
            != old.attempted_model_rounds
            or checkpoint.completed_model_rounds
            != old.completed_model_rounds
            or checkpoint.committed_tool_count
            != old.committed_tool_results
        ):
            raise IntegrityViolation(
                "Lease renewal requires a matching checkpoint"
            )

        # recheck ownership immediately before the database update
        self._check_owner(
            old,
            owner_id,
            owner_epoch,
        )

        now = datetime.now(timezone.utc)

        if old.lease_until <= now:
            raise OwnershipConflict(
                "Run lease has expired"
            )

        new = Run.model_validate({
            **old.model_dump(),
            "version": old.version + 1,
            "lease_until": lease_until,
            "updated_at": max(
                now,
                old.updated_at,
            ),
        })

        # compare and swap inside the existing write transaction
        cursor = self._execute(
            "UPDATE runs SET version=?, data=? "
            "WHERE run_id=? AND version=? "
            "AND owner_id=? AND owner_epoch=?",
            (
                new.version,
                new.to_json(),
                str(run_id),
                expected_version,
                str(owner_id),
                owner_epoch,
            ),
        )

        if cursor.rowcount != 1:
            raise OwnershipConflict(
                "Lease renewal lost execution ownership"
            )

        # refresh the checkpoint without changing execution progress
        draft = checkpoint.model_copy(
            deep=True,
            update={
                "checkpoint_id": uuid4(),
                "created_at": max(
                    now,
                    checkpoint.created_at,
                ),
                "run_version": new.version,
                "checksum": None,
            },
        )

        saved = self.save_checkpoint(
            draft,
            new.version,
            owner_id,
            owner_epoch,
            allow_sensitive=True,
        )

        # retain the original owner and fencing epoch
        self._check_owner(
            new,
            owner_id,
            owner_epoch,
        )

        return new, saved
    
    @_atomic_write
    def takeover_run(
        self,
        run_id: UUID,
        approval: "TakeoverApproval",
        lease_until: datetime,
        *,
        current_config: ExecutionConfig,
        current_max_steps: int,
        workspace: str | Path,
        current_system_prompt: str,
        current_skill_digest: str | None = None,
        current_embedding_model: str | None = None,
        allow_sensitive: bool = False,
    ) -> tuple[Run, Checkpoint]:
        """transfer ownership and restore a safe boundary atomically."""

        from devagent.memory.recovery import InvalidRecoveryState
        from devagent.memory.recovery_takeover import (
            TakeoverApproval,
            validate_takeover_candidate,
        )

        if allow_sensitive is not True:
            raise IntegrityViolation(
                "Explicit checkpoint persistence authorization required"
            )

        if not isinstance(approval, TakeoverApproval):
            raise InvalidRecoveryState(
                "takeover approval is required"
            )

        old = self.get_run(run_id)

        now = datetime.now(timezone.utc)

        if (
            not isinstance(lease_until, datetime)
            or lease_until.tzinfo is None
            or lease_until.utcoffset()
            != timezone.utc.utcoffset(None)
            or lease_until <= now
        ):
            raise ValueError(
                "New lease must expire in the future in UTC"
            )

        # validate the exact recovery snapshot
        checkpoint = validate_takeover_candidate(
            self,
            run=old,
            approval=approval,
            now=now,
            current_config=current_config,
            current_max_steps=current_max_steps,
            workspace=workspace,
            current_system_prompt=current_system_prompt,
            current_skill_digest=current_skill_digest,
            current_embedding_model=current_embedding_model,
        )

        self._require_created(run_id)
        self._require_status_consistent(old)

        # recheck time-sensitive conditions before transferring
        now = datetime.now(timezone.utc)

        if approval.approved_until <= now:
            raise InvalidRecoveryState(
                "takeover approval has expired"
            )

        if old.lease_until is None or old.lease_until > now:
            raise OwnershipConflict(
                "Previous owner still holds an active lease"
            )

        if lease_until <= now:
            raise OwnershipConflict(
                "New lease has already expired"
            )

        # increment the fencing epoch exactly once
        transferred = Run.model_validate({
            **old.model_dump(),
            "owner_id": approval.new_owner_id,
            "owner_epoch": old.owner_epoch + 1,
            "lease_until": lease_until,
            "version": old.version + 1,
            "updated_at": max(now, old.updated_at),
        })

        # atomically replace the previous execution owner
        cursor = self._execute(
            "UPDATE runs "
            "SET version=?, owner_id=?, owner_epoch=?, data=? "
            "WHERE run_id=? AND version=? "
            "AND owner_id=? AND owner_epoch=? AND status=?",
            (
                transferred.version,
                str(transferred.owner_id),
                transferred.owner_epoch,
                transferred.to_json(),
                str(run_id),
                old.version,
                str(old.owner_id),
                old.owner_epoch,
                old.status.value,
            ),
        )

        if cursor.rowcount != 1:
            raise OwnershipConflict(
                "Takeover lost ownership compare-and-swap"
            )

        current = transferred
        saved = checkpoint

        new_owner = transferred.owner_id
        new_epoch = transferred.owner_epoch

        def save_transition(destination, event_type, recovery=None):
            nonlocal current, saved

            timestamp = max(
                datetime.now(timezone.utc),
                current.updated_at,
            )

            target = transition_run(
                current,
                destination,
                now=timestamp,
                recovery=recovery,
            )

            draft = saved.model_copy(
                deep=True,
                update={
                    "checkpoint_id": uuid4(),
                    "created_at": max(
                        timestamp,
                        saved.created_at,
                    ),
                    "run_version": target.version,
                    "run_status": target.status,
                    "checksum": None,
                },
            )

            execution_event = ExecutionEvent(
                run_id=run_id,
                seq=1,
                event_type=event_type,
                operation_id=uuid4(),
            )

            saved = self.save_checkpoint(
                draft,
                current.version,
                new_owner,
                new_epoch,
                run=target,
                event=execution_event,
                recovery=recovery,
                allow_sensitive=True,
            )

            current = self.get_run(run_id)

        # record interruption if the previous worker was running
        if current.status == RunStatus.RUNNING:
            save_transition(
                RunStatus.INTERRUPTED,
                EventType.RUN_INTERRUPTED,
            )

        # bind recovery authorization to the new intermediate version
        authorization = RecoveryAuthorization(
            run_id=current.run_id,
            run_version=current.version,
            executor_quiescence=(
                approval.executor_quiescence
            ),
            external_operations_quiescence=(
                approval.external_operations_quiescence
            ),
            exclusive_ownership=(
                f"sqlite-cas:{new_owner}:{new_epoch}"
            ),
            workspace_and_config=(
                f"{checkpoint.configuration_fingerprint}:"
                f"{checkpoint.workspace_fingerprint}"
            ),
            checkpoint_integrity=(
                f"checkpoint:{saved.checkpoint_id}"
            ),
            uncertain_side_effects=(
                approval.uncertain_side_effects
            ),
        )

        # resume the logical run state under the new owner
        save_transition(
            RunStatus.RUNNING,
            EventType.RUN_RESUMED,
            recovery=authorization,
        )

        if approval.approved_until <= datetime.now(timezone.utc):
            raise InvalidRecoveryState(
                "takeover approval has expired"
            )

        self._check_owner(
            current,
            new_owner,
            new_epoch,
        )

        return current, saved
    @_atomic_write
    def update_run(self, run: Run, expected_version: int, owner_id: UUID, owner_epoch: int,
                   recovery: RecoveryAuthorization | None = None) -> Run:
        if not isinstance(run, Run):
            raise TypeError("run must be Run")
        if type(expected_version) is not int or expected_version < 0 or run.version != expected_version + 1:
            raise ValueError("Invalid expected or target version")
        if not isinstance(owner_id, UUID) or type(owner_epoch) is not int:
            raise ValueError("Invalid ownership condition")
        old = self.get_run(run.run_id)
        if old.version != expected_version:
            raise VersionConflict("Run version conflict")
        if old.owner_id != owner_id or old.owner_epoch != owner_epoch or old.owner_id is None:
            raise OwnershipConflict("Run ownership mismatch")
        if old.lease_until is None or old.lease_until <= datetime.now(timezone.utc):
            raise OwnershipConflict("Run lease has expired")
        for field in ("session_id", "parent_run_id", "created_at", "task", "workspace",
                      "execution_config", "max_steps", "owner_id", "owner_epoch",
                      "lease_until", "schema_version"):
            if getattr(old, field) != getattr(run, field):
                raise ValueError("Immutable run metadata changed")
        for field in ("attempted_model_rounds", "completed_model_rounds", "committed_tool_results"):
            if getattr(run, field) < getattr(old, field):
                raise ValueError("Run counters cannot decrease")
        if run.updated_at < old.updated_at:
            raise ValueError("Run timestamp cannot go backwards")
        if old.status != run.status:
            transition_run(old, run.status, recovery=recovery, now=run.updated_at)
        elif old.status in (RunStatus.COMPLETED, RunStatus.FAILED):
            raise ValueError("Terminal run cannot be updated")
        cols = self._run_columns(run)
        now = datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
        cursor = self._execute(
            "UPDATE runs SET status=?, version=?, owner_id=?, owner_epoch=?, "
            "max_steps=?, attempted=?, completed=?, data=? "
            "WHERE run_id=? AND version=? AND owner_id=? AND owner_epoch=? "
            "AND json_extract(data,'$.lease_until') > ?",
            (cols[2], cols[3], cols[4], cols[5], cols[6], cols[7], cols[8], cols[9],
             cols[0], expected_version, str(owner_id), owner_epoch, now),
        )
        if cursor.rowcount != 1:
            raise OwnershipConflict("Run ownership or lease unavailable")
        return run

    def _decode_event(self, row):
        if row is None:
            raise RecordNotFound("Event not found")
        try:
            event = ExecutionEvent.from_json(row[3])
            if (str(event.event_id), str(event.run_id), event.seq) != row[:3]:
                raise ValueError
            validate_event(event)
            return event
        except Exception:
            raise CorruptedRecord("Stored event is invalid or inconsistent") from None

    def get_event(self, event_id: UUID) -> ExecutionEvent:
        if not isinstance(event_id, UUID) or event_id.int == 0:
            raise ValueError("Invalid event identifier")
        row = self._execute(
            "SELECT event_id, run_id, seq, data FROM execution_events WHERE event_id=?",
            (str(event_id),),
        ).fetchone()
        return self._decode_event(row)

    def list_events(self, run_id: UUID, after_sequence: int = 0, limit: int = 100) -> list[ExecutionEvent]:
        if not isinstance(run_id, UUID) or run_id.int == 0:
            raise ValueError("Invalid run identifier")
        if type(after_sequence) is not int or not 0 <= after_sequence <= 2**63 - 1:
            raise ValueError("Invalid event cursor")
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("Invalid event limit")
        self.get_run(run_id)
        rows = self._execute(
            "SELECT event_id, run_id, seq, data FROM execution_events "
            "WHERE run_id=? AND seq>? ORDER BY seq LIMIT ?",
            (str(run_id), after_sequence, limit),
        )
        return [self._decode_event(row) for row in rows]

    def latest_event(self, run_id: UUID) -> ExecutionEvent | None:
        if not isinstance(run_id, UUID) or run_id.int == 0:
            raise ValueError("Invalid run identifier")
        self.get_run(run_id)
        row = self._execute(
            "SELECT event_id, run_id, seq, data FROM execution_events "
            "WHERE run_id=? ORDER BY seq DESC LIMIT 1", (str(run_id),),
        ).fetchone()
        return None if row is None else self._decode_event(row)

    def _insert_event(self, event: ExecutionEvent) -> ExecutionEvent:
        validate_event(event)
        previous = self._execute(
            "SELECT COALESCE(MAX(seq), 0) FROM execution_events WHERE run_id=?",
            (str(event.run_id),),
        ).fetchone()[0]
        if previous >= 2**63 - 1:
            raise InvalidEvent("Event sequence exhausted")
        sequence = previous + 1
        saved = ExecutionEvent.model_validate({**event.model_dump(), "seq": sequence})
        self._execute(
            "INSERT INTO execution_events (event_id,run_id,seq,data) VALUES (?,?,?,?)",
            (str(saved.event_id), str(saved.run_id), saved.seq, saved.to_json()),
        )
        return saved

    def _require_new_event(self, event: ExecutionEvent) -> None:
        if self._execute("SELECT 1 FROM execution_events WHERE event_id=?", (str(event.event_id),)).fetchone():
            raise DuplicateRecord("Event already exists")

    def _require_created(self, run_id: UUID) -> None:
        row = self._execute(
            "SELECT event_id,run_id,seq,data FROM execution_events WHERE run_id=? AND seq=1",
            (str(run_id),),
        ).fetchone()
        if row is None or self._decode_event(row).event_type != EventType.RUN_CREATED:
            raise InvalidEvent("Run lacks a creation event")

    def _require_status_consistent(self, run: Run) -> None:
        row = self._execute(
            "SELECT event_id,run_id,seq,data FROM execution_events WHERE run_id=? "
            "AND json_extract(data,'$.event_type') IN "
            "('RUN_CREATED','RUN_STARTED','TOOL_STARTED','TOOL_FINISHED','TOOL_FAILED',"
            "'RUN_INTERRUPTED','RUN_RESUMED','RUN_COMPLETED','RUN_FAILED') "
            "ORDER BY seq DESC LIMIT 1", (str(run.run_id),),
        ).fetchone()
        status_for_event = {
            EventType.RUN_CREATED: RunStatus.PENDING,
            EventType.RUN_STARTED: RunStatus.RUNNING,
            EventType.RUN_RESUMED: RunStatus.RUNNING,
            EventType.TOOL_STARTED: RunStatus.WAITING_TOOL,
            EventType.TOOL_FINISHED: RunStatus.RUNNING,
            EventType.TOOL_FAILED: RunStatus.RUNNING,
            EventType.RUN_INTERRUPTED: RunStatus.INTERRUPTED,
            EventType.RUN_COMPLETED: RunStatus.COMPLETED,
            EventType.RUN_FAILED: RunStatus.FAILED,
        }
        if row is None or status_for_event.get(self._decode_event(row).event_type) != run.status:
            raise InvalidEvent("Run status does not match event history")

    def _check_call_lifecycle(self, event: ExecutionEvent) -> None:
        starts = {EventType.MODEL_STARTED, EventType.TOOL_STARTED}
        endings = {EventType.MODEL_FINISHED, EventType.MODEL_FAILED,
                   EventType.TOOL_FINISHED, EventType.TOOL_FAILED}
        if event.event_type not in starts | endings:
            return
        rows = self._execute(
            "SELECT event_id,run_id,seq,data FROM execution_events "
            "WHERE run_id=? AND json_extract(data,'$.operation_id')=? ORDER BY seq",
            (str(event.run_id), str(event.operation_id)),
        )
        decoded = (self._decode_event(row) for row in rows)
        related = [item for item in decoded if item.event_type in starts | endings]
        if event.event_type in starts:
            if related:
                raise InvalidEvent("Invocation already exists")
            if event.event_type == EventType.TOOL_STARTED:
                row = self._execute(
                    "SELECT 1 FROM execution_events WHERE run_id=? "
                    "AND json_extract(data,'$.event_type')=? "
                    "AND json_extract(data,'$.round_number')=? "
                    "AND json_extract(data,'$.tool_call_id')=? LIMIT 1",
                    (str(event.run_id), EventType.TOOL_STARTED.value,
                     event.round_number, event.tool_call_id),
                ).fetchone()
                if row is not None:
                    raise InvalidEvent("Tool call id already exists in round")
            return
        start_kind = (EventType.MODEL_STARTED if event.event_type in
                      (EventType.MODEL_FINISHED, EventType.MODEL_FAILED) else EventType.TOOL_STARTED)
        if len(related) != 1 or related[0].event_type != start_kind:
            raise InvalidEvent("Invocation has no unique unfinished start")
        start = related[0]
        if start.round_number != event.round_number or start.tool_call_id != event.tool_call_id:
            raise InvalidEvent("Invocation correlation mismatch")

    def _check_owner(self, run: Run, owner_id: UUID, owner_epoch: int) -> None:
        if (not isinstance(owner_id, UUID) or type(owner_epoch) is not int
                or run.owner_id is None or run.owner_id != owner_id or run.owner_epoch != owner_epoch
                or run.lease_until is None or run.lease_until <= datetime.now(timezone.utc)):
            raise OwnershipConflict("Run ownership or lease unavailable")

    def _require_no_unfinished_calls(self, run_id: UUID) -> None:
        rows = self._execute(
            "SELECT event_id,run_id,seq,data FROM execution_events WHERE run_id=? ORDER BY seq",
            (str(run_id),),
        )
        pending = set()
        for row in rows:
            item = self._decode_event(row)
            if item.event_type in (EventType.MODEL_STARTED, EventType.TOOL_STARTED):
                pending.add(item.operation_id)
            elif item.event_type in (EventType.MODEL_FINISHED, EventType.MODEL_FAILED,
                                     EventType.TOOL_FINISHED, EventType.TOOL_FAILED):
                pending.discard(item.operation_id)
        if pending:
            raise InvalidEvent("Run has unfinished invocations")

    @_atomic_write
    def create_run_with_event(self, run: Run, event: ExecutionEvent) -> ExecutionEvent:
        if not isinstance(run, Run) or not isinstance(event, ExecutionEvent):
            raise InvalidEvent("Invalid run or event")
        if event.run_id != run.run_id or event.event_type != EventType.RUN_CREATED:
            raise InvalidEvent("Expected matching run creation event")
        validate_event(event)
        self._require_new_event(event)
        self.create_run(run)
        saved = self._insert_event(event)
        self._created_guards.add(run.run_id)
        return saved

    @_atomic_write
    def append_event(self, event: ExecutionEvent, owner_id: UUID, owner_epoch: int) -> ExecutionEvent:
        if not isinstance(event, ExecutionEvent):
            raise InvalidEvent("Invalid event")
        validate_event(event)
        run = self.get_run(event.run_id)
        self._check_owner(run, owner_id, owner_epoch)
        self._require_new_event(event)
        self._require_created(run.run_id)
        self._require_status_consistent(run)
        if event.round_number is not None and event.round_number > run.max_steps:
            raise InvalidEvent("Event round exceeds run limit")
        if run.status != RunStatus.RUNNING or event.event_type not in (
                EventType.MODEL_STARTED, EventType.MODEL_FINISHED, EventType.MODEL_FAILED):
            raise InvalidEvent("Event is not allowed for current run status")
        self._check_call_lifecycle(event)
        self._check_owner(run, owner_id, owner_epoch)
        saved = self._insert_event(event)
        self._check_owner(run, owner_id, owner_epoch)
        self._event_guards.add((run.run_id, owner_id, owner_epoch))
        return saved

    @_atomic_write
    def transition_run_with_event(self, run: Run, expected_version: int, owner_id: UUID,
                                  owner_epoch: int, event: ExecutionEvent,
                                  recovery: RecoveryAuthorization | None = None) -> tuple[Run, ExecutionEvent]:
        if not isinstance(run, Run) or not isinstance(event, ExecutionEvent) or event.run_id != run.run_id:
            raise InvalidEvent("Invalid run or event")
        validate_event(event)
        old = self.get_run(run.run_id)
        if old.version != expected_version:
            raise VersionConflict("Run version conflict")
        self._require_created(run.run_id)
        self._check_owner(old, owner_id, owner_epoch)
        self._require_new_event(event)
        self._require_status_consistent(old)
        if event.round_number is not None and event.round_number > old.max_steps:
            raise InvalidEvent("Event round exceeds run limit")
        mapping = {
            (RunStatus.PENDING, RunStatus.RUNNING): {EventType.RUN_STARTED},
            (RunStatus.RUNNING, RunStatus.WAITING_TOOL): {EventType.TOOL_STARTED},
            (RunStatus.WAITING_TOOL, RunStatus.RUNNING): {EventType.TOOL_FINISHED, EventType.TOOL_FAILED},
            (RunStatus.RUNNING, RunStatus.COMPLETED): {EventType.RUN_COMPLETED},
            (RunStatus.INTERRUPTED, RunStatus.RUNNING): {EventType.RUN_RESUMED},
        }
        for source in (RunStatus.PENDING, RunStatus.RUNNING, RunStatus.WAITING_TOOL, RunStatus.INTERRUPTED):
            mapping[(source, RunStatus.FAILED)] = {EventType.RUN_FAILED}
        for source in (RunStatus.PENDING, RunStatus.RUNNING, RunStatus.WAITING_TOOL):
            mapping[(source, RunStatus.INTERRUPTED)] = {EventType.RUN_INTERRUPTED}
        if event.event_type not in mapping.get((old.status, run.status), set()):
            raise InvalidEvent("Event does not match state transition")
        if event.event_type == EventType.RUN_COMPLETED:
            self._require_no_unfinished_calls(run.run_id)
        self._check_call_lifecycle(event)
        updated = self.update_run(run, expected_version, owner_id, owner_epoch, recovery)
        self._check_owner(updated, owner_id, owner_epoch)
        saved = self._insert_event(event)
        self._check_owner(updated, owner_id, owner_epoch)
        self._event_guards.add((updated.run_id, owner_id, owner_epoch))
        return updated, saved

    def _decode_checkpoint(self, row):
        from devagent.memory.checkpoint import MAX_CHECKPOINT_BYTES, verify_checkpoint

        if row is None:
            raise RecordNotFound("Checkpoint not found")
        try:
            if not isinstance(row[3], str) or len(row[3].encode("utf-8")) > MAX_CHECKPOINT_BYTES:
                raise ValueError
            checkpoint = Checkpoint.from_json(row[3])
            if (str(checkpoint.checkpoint_id), str(checkpoint.run_id), checkpoint.through_seq) != row[:3]:
                raise ValueError
            verify_checkpoint(checkpoint)
            event_row = self._execute(
                "SELECT event_id,run_id,seq,data FROM execution_events WHERE run_id=? AND seq=?",
                (str(checkpoint.run_id), checkpoint.through_seq),
            ).fetchone()
            event = self._decode_event(event_row)
            if (event.event_type != EventType.CHECKPOINT_CREATED
                    or event.payload.get("checkpoint_id") != str(checkpoint.checkpoint_id)):
                raise ValueError
            self._validate_checkpoint_events(checkpoint)
            run = self.get_run(checkpoint.run_id)
            if (checkpoint.original_task != run.task or checkpoint.run_version > run.version
                    or checkpoint.attempted_model_rounds > run.attempted_model_rounds
                    or checkpoint.completed_model_rounds > run.completed_model_rounds
                    or checkpoint.committed_tool_count > run.committed_tool_results):
                raise ValueError
            if checkpoint.run_version == run.version and (
                    checkpoint.run_status != run.status
                    or checkpoint.attempted_model_rounds != run.attempted_model_rounds
                    or checkpoint.completed_model_rounds != run.completed_model_rounds
                    or checkpoint.committed_tool_count != run.committed_tool_results):
                raise ValueError
            return checkpoint
        except Exception:
            raise CorruptedRecord("Stored checkpoint is invalid or inconsistent") from None

    def get_checkpoint(self, checkpoint_id: UUID) -> Checkpoint:
        from devagent.memory.checkpoint import MAX_CHECKPOINT_BYTES
        if not isinstance(checkpoint_id, UUID) or checkpoint_id.int == 0:
            raise ValueError("Invalid checkpoint identifier")
        row = self._execute(
            "SELECT checkpoint_id,run_id,through_seq,CASE WHEN length(CAST(data AS BLOB))<=? "
            "THEN data ELSE NULL END FROM checkpoints WHERE checkpoint_id=?",
            (MAX_CHECKPOINT_BYTES, str(checkpoint_id)),
        ).fetchone()
        return self._decode_checkpoint(row)

    def list_checkpoints(self, run_id: UUID, after_sequence: int = 0, limit: int = 10) -> list[Checkpoint]:
        from devagent.memory.checkpoint import MAX_CHECKPOINT_BYTES
        if not isinstance(run_id, UUID) or run_id.int == 0:
            raise ValueError("Invalid run identifier")
        if type(after_sequence) is not int or not 0 <= after_sequence <= 2**63 - 1:
            raise ValueError("Invalid checkpoint cursor")
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Invalid checkpoint limit")
        self.get_run(run_id)
        rows = self._execute(
            "SELECT checkpoint_id,run_id,through_seq,CASE WHEN length(CAST(data AS BLOB))<=? "
            "THEN data ELSE NULL END FROM checkpoints "
            "WHERE run_id=? AND through_seq>? ORDER BY through_seq LIMIT ?",
            (MAX_CHECKPOINT_BYTES, str(run_id), after_sequence, limit),
        )
        return [self._decode_checkpoint(row) for row in rows]

    def latest_checkpoint(self, run_id: UUID) -> Checkpoint | None:
        from devagent.memory.checkpoint import MAX_CHECKPOINT_BYTES
        if not isinstance(run_id, UUID) or run_id.int == 0:
            raise ValueError("Invalid run identifier")
        self.get_run(run_id)
        row = self._execute(
            "SELECT checkpoint_id,run_id,through_seq,CASE WHEN length(CAST(data AS BLOB))<=? "
            "THEN data ELSE NULL END FROM checkpoints "
            "WHERE run_id=? ORDER BY through_seq DESC LIMIT 1", (MAX_CHECKPOINT_BYTES, str(run_id)),
        ).fetchone()
        return None if row is None else self._decode_checkpoint(row)

    def _validate_checkpoint_events(self, checkpoint: Checkpoint) -> None:
        row = self._execute(
            "SELECT event_id,run_id,seq,data FROM execution_events WHERE run_id=? AND seq<? "
            "AND json_extract(data,'$.event_type') IN "
            "('RUN_CREATED','RUN_STARTED','TOOL_STARTED','TOOL_FINISHED','TOOL_FAILED',"
            "'RUN_INTERRUPTED','RUN_RESUMED','RUN_COMPLETED','RUN_FAILED') "
            "ORDER BY seq DESC LIMIT 1", (str(checkpoint.run_id), checkpoint.through_seq),
        ).fetchone()
        state_for_event = {
            EventType.RUN_CREATED: RunStatus.PENDING, EventType.RUN_STARTED: RunStatus.RUNNING,
            EventType.RUN_RESUMED: RunStatus.RUNNING, EventType.TOOL_STARTED: RunStatus.WAITING_TOOL,
            EventType.TOOL_FINISHED: RunStatus.RUNNING, EventType.TOOL_FAILED: RunStatus.RUNNING,
            EventType.RUN_INTERRUPTED: RunStatus.INTERRUPTED, EventType.RUN_COMPLETED: RunStatus.COMPLETED,
            EventType.RUN_FAILED: RunStatus.FAILED,
        }
        if row is None or state_for_event.get(self._decode_event(row).event_type) != checkpoint.run_status:
            raise IntegrityViolation("Checkpoint status does not match event boundary")

        def related(operation_id):
            rows = self._execute(
                "SELECT event_id,run_id,seq,data FROM execution_events WHERE run_id=? "
                "AND json_extract(data,'$.operation_id')=? AND seq<? ORDER BY seq",
                (str(checkpoint.run_id), str(operation_id), checkpoint.through_seq),
            )
            return [self._decode_event(row) for row in rows]

        for round_number, operation_id in enumerate(checkpoint.model_operation_ids, 1):
            events = related(operation_id)
            if (len(events) != 2 or events[0].event_type != EventType.MODEL_STARTED
                    or events[1].event_type != EventType.MODEL_FINISHED
                    or events[0].round_number != events[1].round_number
                    or events[1].round_number != round_number):
                raise IntegrityViolation("Checkpoint model response has no matching events")
            if checkpoint.round_metrics[round_number - 1].get("usage") != events[1].payload.get("usage"):
                raise IntegrityViolation("Checkpoint usage does not match model event")
        current_round = 0
        call_rounds = {}
        results_with_round = []
        for message in checkpoint.raw_history[2:]:
            if message["role"] == "assistant":
                current_round += 1
                for call in message.get("tool_calls", []):
                    call_rounds[call["id"]] = current_round
            elif message["role"] == "tool":
                results_with_round.append((message, call_rounds[message["tool_call_id"]]))
        for result, round_number in results_with_round:
            call_id = result["tool_call_id"]
            events = related(checkpoint.tool_operation_ids[f"{round_number}:{call_id}"])
            if (len(events) != 2 or events[0].event_type != EventType.TOOL_STARTED
                    or events[1].event_type not in (EventType.TOOL_FINISHED, EventType.TOOL_FAILED)
                    or events[0].tool_call_id != call_id or events[1].tool_call_id != call_id
                    or events[0].round_number != round_number or events[1].round_number != round_number
                    or events[1].round_number > checkpoint.current_round):
                raise IntegrityViolation("Checkpoint tool result has no matching events")
            try:
                content = json.loads(result["content"])
                ok = content.get("ok") if isinstance(content, dict) else None
            except (TypeError, ValueError):
                ok = None
            outcome = events[1].payload.get("outcome")
            if ((outcome == "success" and ok is not True)
                    or (ok is True and (events[1].event_type != EventType.TOOL_FINISHED or outcome != "success"))
                    or (ok is False and events[1].event_type != EventType.TOOL_FAILED)):
                raise IntegrityViolation("Checkpoint tool outcome does not match event")
        for pending in checkpoint.pending_tools:
            call_id = pending["id"]
            events = related(checkpoint.tool_operation_ids[f"{call_rounds[call_id]}:{call_id}"])
            if events:
                raise IntegrityViolation("Unstarted tool already has events")
        represented = set(checkpoint.model_operation_ids)
        represented.update(checkpoint.tool_operation_ids[f"{round_number}:{result['tool_call_id']}"]
                           for result, round_number in results_with_round)
        if checkpoint.in_flight_operation_id is not None:
            represented.add(str(checkpoint.in_flight_operation_id))
        rows = self._execute(
            "SELECT event_id,run_id,seq,data FROM execution_events WHERE run_id=? AND seq<? ORDER BY seq",
            (str(checkpoint.run_id), checkpoint.through_seq),
        )
        actual = set()
        for row in rows:
            item = self._decode_event(row)
            if item.event_type in (EventType.MODEL_STARTED, EventType.MODEL_FINISHED,
                                   EventType.MODEL_FAILED, EventType.TOOL_STARTED,
                                   EventType.TOOL_FINISHED, EventType.TOOL_FAILED):
                actual.add(str(item.operation_id))
        if actual != represented:
            raise IntegrityViolation("Checkpoint omits or invents invocation events")
        operation_id = checkpoint.in_flight_operation_id
        if operation_id is None:
            return
        events = related(operation_id)
        if checkpoint.execution_cursor == "model_in_flight":
            kind = EventType.MODEL_STARTED
        elif checkpoint.execution_cursor == "tool_in_flight":
            kind = EventType.TOOL_STARTED
        else:
            raise IntegrityViolation("Unexpected in-flight operation")
        matches = [item for item in events if item.event_type == kind]
        if len(matches) != 1 or len(events) != 1:
            raise IntegrityViolation("Checkpoint operation does not match event history")
        item = matches[0]
        if (item.round_number != checkpoint.current_round
                or item.tool_call_id != checkpoint.in_flight_tool_call_id):
            raise IntegrityViolation("Checkpoint operation does not match event history")

    @_atomic_write
    def save_checkpoint(self, checkpoint: Checkpoint, expected_version: int, owner_id: UUID,
                        owner_epoch: int, *, run: Run | None = None,
                        event: ExecutionEvent | None = None,
                        recovery: RecoveryAuthorization | None = None,
                        allow_sensitive: bool = False) -> Checkpoint:
        from devagent.memory.checkpoint import preflight_checkpoint, seal_checkpoint

        if allow_sensitive is not True:
            raise IntegrityViolation("Explicit checkpoint persistence authorization required")
        if not isinstance(checkpoint, Checkpoint):
            raise TypeError("checkpoint must be Checkpoint")
        preflight_checkpoint(checkpoint)
        if checkpoint.checksum is not None:
            raise IntegrityViolation("Checkpoint draft must not already be sealed")
        if type(expected_version) is not int or expected_version < 0:
            raise ValueError("Invalid expected version")
        old = self.get_run(checkpoint.run_id)
        if old.version != expected_version:
            raise VersionConflict("Run version conflict")
        self._check_owner(old, owner_id, owner_epoch)
        self._require_created(old.run_id)
        self._require_status_consistent(old)
        if old.status in (RunStatus.COMPLETED, RunStatus.FAILED):
            raise IntegrityViolation("Cannot append to a terminal run")
        if self._execute("SELECT 1 FROM checkpoints WHERE checkpoint_id=?", (str(checkpoint.checkpoint_id),)).fetchone():
            raise DuplicateRecord("Checkpoint already exists")
        if run is not None:
            if event is None or run.run_id != checkpoint.run_id:
                raise IntegrityViolation("Checkpoint transition requires matching event")
            if run.status == old.status:
                current = self.update_run(run, expected_version, owner_id, owner_epoch, recovery)
                self.append_event(event, owner_id, owner_epoch)
            else:
                current, _ = self.transition_run_with_event(run, expected_version, owner_id, owner_epoch, event, recovery)
        else:
            current = old
            if event is not None:
                if event.run_id != checkpoint.run_id:
                    raise IntegrityViolation("Checkpoint event has a different run")
                self.append_event(event, owner_id, owner_epoch)
        fields = {
            "run_version": current.version,
            "run_status": current.status,
            "attempted_model_rounds": current.attempted_model_rounds,
            "completed_model_rounds": current.completed_model_rounds,
            "committed_tool_count": current.committed_tool_results,
            "max_steps": current.max_steps,
        }
        for name, value in fields.items():
            proposed = getattr(checkpoint, name)
            if proposed is not None and proposed != value:
                raise IntegrityViolation("Checkpoint counters disagree with run")
        if checkpoint.original_task != current.task:
            raise IntegrityViolation("Checkpoint task does not match run")
        manifest = checkpoint.fingerprint_manifest
        if not isinstance(manifest, dict):
            raise IntegrityViolation("Checkpoint configuration manifest required")
        known = {"provider": current.execution_config.provider,
                 "model": current.execution_config.model,
                 "retrieval": current.execution_config.retrieval,
                 "skill_identifier": current.execution_config.skill,
                 "max_steps": current.max_steps,
                 "token_budget": current.execution_config.token_budget,
                 "reserved_output_tokens": current.execution_config.reserved_output_tokens,
                 "workspace_identifier": current.workspace}
        if any(manifest.get(key) != value for key, value in known.items()):
            raise IntegrityViolation("Checkpoint configuration does not match run")
        known_schema = current.execution_config.tool_schema_fingerprint
        if known_schema is not None and manifest.get("tool_schema_digest") != known_schema:
            raise IntegrityViolation("Checkpoint tool schema does not match run")
        expected_status = {
            "before_model": {RunStatus.PENDING, RunStatus.RUNNING},
            "model_in_flight": {RunStatus.RUNNING},
            "model_response_committed": {RunStatus.RUNNING},
            "tools_pending": {RunStatus.RUNNING},
            "tool_in_flight": {RunStatus.WAITING_TOOL},
            "tool_results_committed": {RunStatus.RUNNING},
            "final_answer": {RunStatus.COMPLETED},
        }
        failed_transition = (run is not None and current.status == RunStatus.FAILED
                             and event is not None and event.event_type == EventType.RUN_FAILED)
        interrupted_transition = (run is not None and current.status == RunStatus.INTERRUPTED
                                  and event is not None and event.event_type == EventType.RUN_INTERRUPTED)
        if (current.status not in expected_status.get(checkpoint.execution_cursor, set())
                and not failed_transition and not interrupted_transition):
            raise IntegrityViolation("Checkpoint cursor does not match run status")
        previous = self.latest_checkpoint(current.run_id)
        if previous is not None:
            if (checkpoint.original_system_prompt != previous.original_system_prompt
                    or checkpoint.original_task != previous.original_task
                    or checkpoint.initial_evidence != previous.initial_evidence
                    or checkpoint.configuration_fingerprint != previous.configuration_fingerprint
                    or checkpoint.raw_history[:len(previous.raw_history)] != previous.raw_history
                    or checkpoint.committed_model_responses[:len(previous.committed_model_responses)] != previous.committed_model_responses
                    or checkpoint.committed_tool_results[:len(previous.committed_tool_results)] != previous.committed_tool_results):
                raise IntegrityViolation("Checkpoint history cannot move backwards")
        created = ExecutionEvent(run_id=current.run_id, seq=1,
                                 event_type=EventType.CHECKPOINT_CREATED,
                                 operation_id=uuid4(),
                                 payload={"checkpoint_id": str(checkpoint.checkpoint_id)})
        self._require_new_event(created)
        saved_event = self._insert_event(created)
        fields.update(through_seq=saved_event.seq, checkpoint_sequence=saved_event.seq, checksum=None)
        snapshot = Checkpoint.model_validate({**checkpoint.model_dump(), **fields})
        sealed = seal_checkpoint(snapshot)
        self._validate_checkpoint_events(sealed)
        self._execute(
            "INSERT INTO checkpoints (checkpoint_id,run_id,through_seq,data) VALUES (?,?,?,?)",
            (str(sealed.checkpoint_id), str(sealed.run_id), sealed.through_seq, sealed.to_json()),
        )
        self._check_owner(current, owner_id, owner_epoch)
        self._event_guards.add((current.run_id, owner_id, owner_epoch))
        return sealed
