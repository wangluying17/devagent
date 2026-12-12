"""Pure run-state transitions; this module does not verify recovery evidence.

These local transitions are not database transactions, leases, or fencing.
"""

from dataclasses import dataclass, fields
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from uuid import UUID

from devagent.memory.models import Run, RunStatus


class InvalidStateTransition(ValueError):
    """The requested logical state change is not allowed."""


class RecoveryNotAuthorized(InvalidStateTransition):
    """The requested resume lacks matching, complete recovery attestations."""


# the table follows the phase 4.1 state diagram, including early failure and
# interruption before a run starts. Self transitions are not events.
_TRANSITIONS = MappingProxyType({
    RunStatus.PENDING: frozenset({RunStatus.RUNNING, RunStatus.FAILED, RunStatus.INTERRUPTED}),
    RunStatus.RUNNING: frozenset({RunStatus.WAITING_TOOL, RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.INTERRUPTED}),
    RunStatus.WAITING_TOOL: frozenset({RunStatus.RUNNING, RunStatus.FAILED, RunStatus.INTERRUPTED}),
    RunStatus.INTERRUPTED: frozenset({RunStatus.RUNNING, RunStatus.FAILED}),
    RunStatus.COMPLETED: frozenset(),
    RunStatus.FAILED: frozenset(),
})


@dataclass(frozen=True)
class RecoveryAuthorization:
    """Caller-supplied references to checks, bound to one version of a run.

    These strings are attestations, not evidence verified by this module. A
    future recovery coordinator must actually establish each condition and
    obtain exclusive ownership before using this local transition function.
    A value here cannot stop an in-flight external operation.
    """

    run_id: UUID
    run_version: int
    executor_quiescence: str
    external_operations_quiescence: str
    exclusive_ownership: str
    workspace_and_config: str
    checkpoint_integrity: str
    uncertain_side_effects: str

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, UUID):
            raise TypeError("run_id must be a UUID")
        if type(self.run_version) is not int or self.run_version < 0:
            raise ValueError("run_version must be a nonnegative integer")
        for field in fields(self)[2:]:
            value = getattr(self, field.name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field.name} must be a nonempty attestation reference")


def _require_status(status: RunStatus) -> None:
    if not isinstance(status, RunStatus):
        raise TypeError("status must be a RunStatus")


def is_terminal(status: RunStatus) -> bool:
    """Return whether the state has no outgoing transitions."""
    _require_status(status)
    return not _TRANSITIONS[status]


def allowed_transitions(status: RunStatus) -> frozenset[RunStatus]:
    """Return logical destinations; recovery checks are separate."""
    _require_status(status)
    return _TRANSITIONS[status]


def can_transition(source: RunStatus, destination: RunStatus) -> bool:
    """Check only the transition table, not recovery readiness."""
    _require_status(source)
    _require_status(destination)
    return destination in _TRANSITIONS[source]


def transition_run(
    run: Run,
    destination: RunStatus,
    *,
    recovery: RecoveryAuthorization | None = None,
    now: datetime | None = None,
) -> Run:
    """Return a validated new Run; never mutate the supplied object.

    A matching authorization is necessary for INTERRUPTED -> RUNNING but is
    not sufficient proof of real-world safety. Time must be aware UTC and may
    not move the run's update time backwards.
    """
    if not isinstance(run, Run):
        raise TypeError("run must be a Run")
    _require_status(destination)
    if not can_transition(run.status, destination):
        raise InvalidStateTransition(f"Cannot transition {run.status.value} to {destination.value}")
    if run.status == RunStatus.INTERRUPTED and destination == RunStatus.RUNNING:
        if (
            not isinstance(recovery, RecoveryAuthorization)
            or recovery.run_id != run.run_id
            or recovery.run_version != run.version
        ):
            raise RecoveryNotAuthorized("Recovery requires matching run and version attestations")
    if now is None:
        now = datetime.now(timezone.utc)
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() != timedelta(0):
        raise ValueError("now must be a timezone-aware UTC datetime")
    if now < run.updated_at:
        raise ValueError("now must not precede the run's update time")
    return Run.model_validate({
        **run.model_dump(),
        "status": destination,
        "version": run.version + 1,
        "updated_at": now,
    })
