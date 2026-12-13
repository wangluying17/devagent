from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from devagent.memory.models import (
    Checkpoint,
    ExecutionConfig,
    Run,
    RunStatus,
)
from devagent.memory.recovery import InvalidRecoveryState
from devagent.memory.recovery_config import (
    verify_recovery_configuration,
)
from devagent.memory.recovery_model import (
    recover_model_operations,
)
from devagent.memory.recovery_plan import (
    NextAction,
    _assess_recovery,
    _read_event_history,
)
from devagent.memory.recovery_tools import (
    recover_tool_operations,
)
from devagent.memory.recovery_workspace import (
    verify_recovery_workspace,
)
from devagent.memory.store import ExecutionStore


@dataclass(frozen=True)
class TakeoverApproval:
    """external attestations bound to an exact execution snapshot."""

    run_id: UUID
    run_version: int

    previous_owner_id: UUID
    previous_owner_epoch: int

    checkpoint_id: UUID
    through_seq: int

    new_owner_id: UUID
    approved_until: datetime

    executor_quiescence: str = field(repr=False)
    external_operations_quiescence: str = field(repr=False)
    uncertain_side_effects: str = field(repr=False)

    def __post_init__(self):
        for value in (
            self.run_id,
            self.previous_owner_id,
            self.checkpoint_id,
            self.new_owner_id,
        ):
            if (
                not isinstance(value, UUID)
                or value.int == 0
            ):
                raise ValueError("invalid approval identifier")

        if self.new_owner_id == self.previous_owner_id:
            raise ValueError(
                "takeover requires a different owner"
            )

        for value, minimum in (
            (self.run_version, 0),
            (self.previous_owner_epoch, 1),
            (self.through_seq, 1),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(
                    "invalid approval counter"
                )

        if (
            not isinstance(self.approved_until, datetime)
            or self.approved_until.tzinfo is None
            or self.approved_until.utcoffset()
            != timezone.utc.utcoffset(None)
        ):
            raise ValueError(
                "approval expiry must use UTC"
            )

        for value in (
            self.executor_quiescence,
            self.external_operations_quiescence,
            self.uncertain_side_effects,
        ):
            if (
                not isinstance(value, str)
                or not value.strip()
                or len(value) > 512
            ):
                raise ValueError(
                    "missing or invalid approval evidence"
                )


def validate_takeover_candidate(
    store: ExecutionStore,
    *,
    run: Run,
    approval: TakeoverApproval,
    now: datetime,
    current_config: ExecutionConfig,
    current_max_steps: int,
    workspace: str | Path,
    current_system_prompt: str,
    current_skill_digest: str | None = None,
    current_embedding_model: str | None = None,
) -> Checkpoint:
    """validate a takeover candidate inside an existing transaction."""

    if not isinstance(approval, TakeoverApproval):
        raise InvalidRecoveryState(
            "takeover approval is required"
        )

    if approval.approved_until <= now:
        raise InvalidRecoveryState(
            "takeover approval has expired"
        )

    if run.status not in {
        RunStatus.RUNNING,
        RunStatus.INTERRUPTED,
    }:
        raise InvalidRecoveryState(
            "unsupported takeover run status"
        )

    # bind approval to the original execution owner
    if (
        approval.run_id != run.run_id
        or approval.run_version != run.version
        or approval.previous_owner_id != run.owner_id
        or approval.previous_owner_epoch != run.owner_epoch
    ):
        raise InvalidRecoveryState(
            "takeover approval does not match current run"
        )

    checkpoint = store.latest_checkpoint(run.run_id)
    latest_event = store.latest_event(run.run_id)

    if checkpoint is None or latest_event is None:
        raise InvalidRecoveryState(
            "takeover requires persisted recovery evidence"
        )

    # reject stale checkpoint approvals
    if (
        checkpoint.checkpoint_id != approval.checkpoint_id
        or checkpoint.through_seq != approval.through_seq
        or latest_event.seq != checkpoint.through_seq
    ):
        raise InvalidRecoveryState(
            "takeover approval does not match current checkpoint"
        )

    events = _read_event_history(
        store,
        run.run_id,
        last_sequence=checkpoint.through_seq,
        page_size=100,
        max_events=10000,
    )

    model_report = recover_model_operations(
        run=run,
        checkpoint=checkpoint,
        events=events,
    )

    tool_report = recover_tool_operations(
        run=run,
        checkpoint=checkpoint,
        events=events,
    )

    plan = _assess_recovery(
        run=run,
        checkpoint=checkpoint,
        model_report=model_report,
        tool_report=tool_report,
        now=now,
    )

    if not plan.takeover_candidate:
        reasons = ", ".join(
            blocker.value
            for blocker in plan.blockers
        )

        raise InvalidRecoveryState(
            f"recovery plan blocks takeover: {reasons}"
        )

    # only support known safe execution boundaries
    if plan.next_action not in {
        NextAction.CALL_MODEL,
        NextAction.EXECUTE_PENDING_TOOLS,
    }:
        raise InvalidRecoveryState(
            "unsupported takeover execution boundary"
        )

    verify_recovery_configuration(
        run=run,
        checkpoint=checkpoint,
        current_config=current_config,
        current_max_steps=current_max_steps,
        current_workspace_identifier=run.workspace,
        current_system_prompt=current_system_prompt,
        current_skill_digest=current_skill_digest,
        current_embedding_model=current_embedding_model,
    )

    verify_recovery_workspace(
        run=run,
        checkpoint=checkpoint,
        workspace=workspace,
    )

    return checkpoint