"""Explicit, single-use authorization for coding operations."""

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from hashlib import sha256
from pathlib import Path
from threading import RLock
from time import monotonic
from typing import Callable
from uuid import UUID, uuid4

import json
import re

from devagent.coding.models import CodingMode
from devagent.coding.policy import CodingPolicy


class ApprovalError(RuntimeError):
    """An operation has not been safely authorized."""


class ApprovalState(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    EXPIRED = "expired"
    CONSUMED = "consumed"


class ApprovalAction(str, Enum):
    APPLY_PATCH = "apply_patch"
    RUN_TESTS = "run_tests"


@dataclass(frozen=True)
class ApprovalRequest:
    request_id: UUID
    run_id: UUID
    workspace: str
    action: ApprovalAction
    digest: str
    state: ApprovalState
    created_at: datetime
    expires_at: float

    @property
    def confirmation(self) -> str:
        return (
            f"APPROVE {self.request_id} "
            f"{self.digest}"
        )


@dataclass(frozen=True)
class ApprovalEvent:
    request_id: UUID
    run_id: UUID
    action: ApprovalAction
    state: ApprovalState
    timestamp: datetime


def operation_digest(payload: dict) -> str:
    """Generate a deterministic digest for an operation."""

    data = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

    return sha256(data).hexdigest()


class ApprovalGate:
    """Manage approvals inside one trusted application process."""

    def __init__(
        self,
        workspace: str | Path,
        mode: CodingMode,
        run_id: UUID,
        *,
        ttl_seconds: int = 300,
        clock: Callable[[], float] = monotonic,
    ):
        if not isinstance(mode, CodingMode):
            raise ValueError("invalid coding mode")

        if not isinstance(run_id, UUID):
            raise ValueError("invalid run id")

        if (
            type(ttl_seconds) is not int
            or not 1 <= ttl_seconds <= 3600
        ):
            raise ValueError(
                "approval ttl must be between 1 and 3600"
            )

        root = Path(workspace).resolve(strict=True)

        if not root.is_dir():
            raise ValueError("workspace is not a directory")

        info = root.stat()

        self._workspace = root
        self._workspace_identity = (
            info.st_dev,
            info.st_ino,
        )

        self._mode = mode
        self._run_id = run_id
        self._policy = CodingPolicy(mode)

        self._ttl_seconds = ttl_seconds
        self._clock = clock

        self._requests: dict[
            UUID, ApprovalRequest
        ] = {}

        self._events: list[ApprovalEvent] = []

        self._lock = RLock()

    @property
    def workspace(self) -> Path:
        return self._workspace

    @property
    def run_id(self) -> UUID:
        return self._run_id

    @property
    def mode(self) -> CodingMode:
        return self._mode

    def check_workspace(self) -> None:
        """Reject a missing or replaced workspace directory."""

        try:
            current = self._workspace.resolve(strict=True)
            info = self._workspace.stat()
        except OSError:
            raise ApprovalError(
                "workspace unavailable"
            ) from None

        identity = (
            info.st_dev,
            info.st_ino,
        )

        if (
            current != self._workspace
            or not self._workspace.is_dir()
            or identity != self._workspace_identity
        ):
            raise ApprovalError(
                "workspace identity changed"
            )

    def require_permission(
        self,
        action: ApprovalAction,
    ) -> None:
        if not isinstance(action, ApprovalAction):
            raise ApprovalError("unknown approval action")

        decision = self._policy.decide(
            action.value
        )

        if decision.decision.value != "require_approval":
            raise ApprovalError(
                f"operation not permitted: {action.value}"
            )

    def _record(
        self,
        request: ApprovalRequest,
    ) -> ApprovalRequest:

        self._requests[
            request.request_id
        ] = request

        self._events.append(
            ApprovalEvent(
                request_id=request.request_id,
                run_id=request.run_id,
                action=request.action,
                state=request.state,
                timestamp=datetime.now(
                    timezone.utc
                ),
            )
        )

        return request

    def _get(
        self,
        request_id: UUID,
    ) -> ApprovalRequest:

        request = self._requests.get(request_id)

        if request is None:
            raise ApprovalError(
                "approval request not found"
            )

        if (
            request.state
            in (
                ApprovalState.PENDING,
                ApprovalState.APPROVED,
            )
            and self._clock() >= request.expires_at
        ):
            request = self._record(
                replace(
                    request,
                    state=ApprovalState.EXPIRED,
                )
            )

        return request

    def request(
        self,
        action: ApprovalAction,
        digest: str,
    ) -> ApprovalRequest:

        self.require_permission(action)

        if (
            not isinstance(digest, str)
            or re.fullmatch(
                r"[0-9a-f]{64}",
                digest,
            ) is None
        ):
            raise ApprovalError(
                "invalid operation digest"
            )

        with self._lock:

            self.check_workspace()

            if len(self._requests) >= 1000:
                raise ApprovalError(
                    "approval request limit reached"
                )

            request = ApprovalRequest(
                request_id=uuid4(),
                run_id=self._run_id,
                workspace=str(self._workspace),
                action=action,
                digest=digest,
                state=ApprovalState.PENDING,
                created_at=datetime.now(
                    timezone.utc
                ),
                expires_at=(
                    self._clock()
                    + self._ttl_seconds
                ),
            )

            return self._record(request)

    def inspect(
        self,
        request_id: UUID,
    ) -> ApprovalRequest:

        with self._lock:
            return self._get(request_id)

    def approve(
        self,
        request_id: UUID,
        *,
        confirmation: str,
    ) -> ApprovalRequest:
        """Called only by the trusted human interaction layer."""

        with self._lock:

            request = self._get(request_id)

            if request.state is not ApprovalState.PENDING:
                raise ApprovalError(
                    "request is not pending"
                )

            self.check_workspace()

            if confirmation != request.confirmation:
                raise ApprovalError(
                    "confirmation does not match"
                )

            return self._record(
                replace(
                    request,
                    state=ApprovalState.APPROVED,
                )
            )

    def deny(
        self,
        request_id: UUID,
    ) -> ApprovalRequest:

        with self._lock:

            request = self._get(request_id)

            if request.state not in (
                ApprovalState.PENDING,
                ApprovalState.APPROVED,
            ):
                raise ApprovalError(
                    "request cannot be denied"
                )

            return self._record(
                replace(
                    request,
                    state=ApprovalState.DENIED,
                )
            )

    def consume(
        self,
        request_id: UUID,
        *,
        action: ApprovalAction,
        digest: str,
    ) -> ApprovalRequest:
        """Consume authorization before starting an operation."""

        with self._lock:

            request = self._get(request_id)

            if request.state is not ApprovalState.APPROVED:
                raise ApprovalError(
                    "operation is not approved"
                )

            self.require_permission(action)
            self.check_workspace()

            if request.action is not action:
                raise ApprovalError(
                    "approval action mismatch"
                )

            if request.digest != digest:
                raise ApprovalError(
                    "approval digest mismatch"
                )

            if request.run_id != self._run_id:
                raise ApprovalError(
                    "approval run mismatch"
                )

            if request.workspace != str(self._workspace):
                raise ApprovalError(
                    "approval workspace mismatch"
                )

            return self._record(
                replace(
                    request,
                    state=ApprovalState.CONSUMED,
                )
            )

    def audit_events(
        self,
    ) -> tuple[ApprovalEvent, ...]:

        with self._lock:
            return tuple(self._events)