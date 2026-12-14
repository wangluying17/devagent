"""Storage contract for explicit, opt-in execution state."""
from contextlib import AbstractContextManager
from datetime import datetime
from typing import Protocol
from uuid import UUID

from devagent.memory.models import Checkpoint, ExecutionEvent, Run, Session
from devagent.runtime.state import RecoveryAuthorization
from pathlib import Path
from typing import TYPE_CHECKING

from devagent.memory.models import ExecutionConfig

if TYPE_CHECKING:
    from devagent.memory.recovery_takeover import TakeoverApproval

class StorageError(RuntimeError):
    """A sanitized storage operation failure."""


class RecordNotFound(StorageError):
    pass


class DuplicateRecord(StorageError):
    pass


class VersionConflict(StorageError):
    pass


class OwnershipConflict(StorageError):
    pass


class UnsupportedSchemaVersion(StorageError):
    pass


class CorruptedRecord(StorageError):
    pass


class LockConflict(StorageError):
    pass


class IntegrityViolation(StorageError):
    pass


class InvalidEvent(IntegrityViolation):
    """An event violates the supported lifecycle or payload contract."""


class ExecutionStore(Protocol):
    def create_session(self, session: Session) -> None: ...
    def get_session(self, session_id: UUID) -> Session: ...
    def list_sessions(self) -> list[Session]: ...
    def update_session(self, session: Session, expected_version: int) -> Session: ...
    def create_run(self, run: Run) -> None: ...
    def get_run(self, run_id: UUID) -> Run: ...
    def list_runs(self, session_id: UUID) -> list[Run]: ...
    def acquire_run(self, run_id: UUID, expected_version: int, owner_id: UUID, lease_until: datetime) -> Run: ...
    def check_run_fence(
        self,
        run_id: UUID,
        expected_version: int,
        owner_id: UUID,
        owner_epoch: int,
    ) -> Run: ...

    def renew_run_lease(
        self,
        run_id: UUID,
        expected_version: int,
        owner_id: UUID,
        owner_epoch: int,
        lease_until: datetime,
        *,
        allow_sensitive: bool = False,
    ) -> tuple[Run, Checkpoint]: ...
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
    ) -> tuple[Run, Checkpoint]: ...

    
    def update_run(self, run: Run, expected_version: int, owner_id: UUID, owner_epoch: int,
                   recovery: RecoveryAuthorization | None = None) -> Run: ...
    def create_run_with_event(self, run: Run, event: ExecutionEvent) -> ExecutionEvent: ...
    def append_event(self, event: ExecutionEvent, owner_id: UUID, owner_epoch: int) -> ExecutionEvent: ...
    def transition_run_with_event(self, run: Run, expected_version: int, owner_id: UUID,
                                  owner_epoch: int, event: ExecutionEvent,
                                  recovery: RecoveryAuthorization | None = None) -> tuple[Run, ExecutionEvent]: ...
    def list_events(self, run_id: UUID, after_sequence: int = 0, limit: int = 100) -> list[ExecutionEvent]: ...
    def get_event(self, event_id: UUID) -> ExecutionEvent: ...
    def latest_event(self, run_id: UUID) -> ExecutionEvent | None: ...
    def save_checkpoint(self, checkpoint: Checkpoint, expected_version: int, owner_id: UUID,
                        owner_epoch: int, *, run: Run | None = None,
                        event: ExecutionEvent | None = None,
                        recovery: RecoveryAuthorization | None = None,
                        allow_sensitive: bool = False) -> Checkpoint: ...
    def get_checkpoint(self, checkpoint_id: UUID) -> Checkpoint: ...
    def list_checkpoints(self, run_id: UUID, after_sequence: int = 0,
                         limit: int = 10) -> list[Checkpoint]: ...
    def latest_checkpoint(self, run_id: UUID) -> Checkpoint | None: ...
    def transaction(self) -> AbstractContextManager: ...
    def close(self) -> None: ...
