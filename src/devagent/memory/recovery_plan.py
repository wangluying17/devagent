from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from uuid import UUID

from devagent.memory.models import (
    Checkpoint,
    ExecutionConfig,
    ExecutionEvent,
    Run,
    RunStatus,
)
from devagent.memory.recovery import InvalidRecoveryState
from devagent.memory.recovery_config import (
    verify_recovery_configuration,
)
from devagent.memory.recovery_model import (
    ModelRecoveryReport,
    recover_model_operations,
)
from devagent.memory.recovery_tools import (
    ToolRecoveryReport,
    recover_tool_operations,
)
from devagent.memory.recovery_workspace import (
    verify_recovery_workspace,
)
from devagent.memory.store import ExecutionStore


class NextAction(str, Enum):
    CALL_MODEL = "call_model"
    EXECUTE_PENDING_TOOLS = "execute_pending_tools"
    REVIEW_RESPONSE = "review_response"
    RESTORE_FINAL_ANSWER = "restore_final_answer"
    NONE = "none"


class RecoveryBlocker(str, Enum):
    TERMINAL_RUN = "terminal_run"
    ACTIVE_LEASE = "active_lease"
    INVALID_OWNERSHIP = "invalid_ownership"
    UNKNOWN_MODEL_OUTCOME = "unknown_model_outcome"
    UNKNOWN_TOOL_OUTCOME = "unknown_tool_outcome"
    FAILED_TOOL_REVIEW = "failed_tool_review"
    MODEL_BUDGET_EXHAUSTED = "model_budget_exhausted"
    RESPONSE_REVIEW_REQUIRED = "response_review_required"


@dataclass(frozen=True)
class RecoveryPlan:
    run_id: UUID
    run_version: int
    run_status: RunStatus

    owner_id: UUID | None
    owner_epoch: int
    lease_until: datetime | None

    checkpoint_id: UUID
    through_seq: int
    inspected_at: datetime

    next_action: NextAction
    blockers: tuple[RecoveryBlocker, ...]

    model_report: ModelRecoveryReport = field(
        repr=False
    )

    tool_report: ToolRecoveryReport = field(
        repr=False
    )

    @property
    def remaining_rounds(self) -> int:
        return self.model_report.budget.remaining_rounds

    @property
    def takeover_candidate(self) -> bool:
        # eligibility for further review, not authorization
        return (
            not self.blockers
            and self.next_action != NextAction.NONE
        )

    @property
    def requires_manual_review(self) -> bool:
        return self.run_status not in {
            RunStatus.COMPLETED,
            RunStatus.FAILED,
        }

    @property
    def execution_authorized(self) -> bool:
        # inspection never authorizes external execution
        return False


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _read_event_history(
    store: ExecutionStore,
    run_id: UUID,
    *,
    last_sequence: int,
    page_size: int,
    max_events: int,
) -> tuple[ExecutionEvent, ...]:
    # reject oversized histories rather than truncating
    if last_sequence > max_events:
        raise InvalidRecoveryState(
            "recovery event limit exceeded"
        )

    events = []
    after_sequence = 0

    while after_sequence < last_sequence:
        page = store.list_events(
            run_id,
            after_sequence=after_sequence,
            limit=min(
                page_size,
                last_sequence - after_sequence,
            ),
        )

        if not page:
            raise InvalidRecoveryState(
                "incomplete recovery event history"
            )

        for event in page:
            expected = after_sequence + 1

            if (
                event.run_id != run_id
                or event.seq != expected
                or event.seq > last_sequence
            ):
                raise InvalidRecoveryState(
                    "invalid recovery event history"
                )

            events.append(event)
            after_sequence = event.seq

    return tuple(events)


def _load_snapshot(
    store: ExecutionStore,
    run_id: UUID,
    *,
    page_size: int,
    max_events: int,
) -> tuple[
    Run,
    Checkpoint,
    tuple[ExecutionEvent, ...],
]:
    # read a consistent database snapshot
    with store.transaction():
        run = store.get_run(run_id)
        checkpoint = store.latest_checkpoint(run_id)
        latest = store.latest_event(run_id)

        if checkpoint is None:
            raise InvalidRecoveryState(
                "run has no persisted checkpoint"
            )

        if latest is None:
            raise InvalidRecoveryState(
                "run has no persisted events"
            )

        if latest.seq != checkpoint.through_seq:
            raise InvalidRecoveryState(
                "checkpoint is not at current event boundary"
            )

        events = _read_event_history(
            store,
            run_id,
            last_sequence=latest.seq,
            page_size=page_size,
            max_events=max_events,
        )

        return run, checkpoint, events


def _next_action(
    checkpoint: Checkpoint,
    tool_report: ToolRecoveryReport,
) -> NextAction:
    cursor = checkpoint.execution_cursor

    if cursor in {
        "before_model",
        "tool_results_committed",
    }:
        return NextAction.CALL_MODEL

    if cursor == "tools_pending":
        if not tool_report.pending_tools:
            raise InvalidRecoveryState(
                "pending tool recovery state is inconsistent"
            )

        return NextAction.EXECUTE_PENDING_TOOLS

    if cursor == "model_response_committed":
        return NextAction.REVIEW_RESPONSE

    if cursor == "final_answer":
        return NextAction.RESTORE_FINAL_ANSWER

    return NextAction.NONE


def _assess_recovery(
    *,
    run: Run,
    checkpoint: Checkpoint,
    model_report: ModelRecoveryReport,
    tool_report: ToolRecoveryReport,
    now: datetime,
) -> RecoveryPlan:
    blockers = []

    next_action = _next_action(
        checkpoint,
        tool_report,
    )

    if run.status in {
        RunStatus.COMPLETED,
        RunStatus.FAILED,
    }:
        blockers.append(
            RecoveryBlocker.TERMINAL_RUN
        )

        next_action = NextAction.NONE

    else:
        # an expired lease is not proof of executor quiescence
        if (
            run.owner_id is None
            or run.owner_id.int == 0
            or run.owner_epoch <= 0
            or run.lease_until is None
        ):
            blockers.append(
                RecoveryBlocker.INVALID_OWNERSHIP
            )

        elif run.lease_until > now:
            blockers.append(
                RecoveryBlocker.ACTIVE_LEASE
            )

    if model_report.requires_reconciliation:
        blockers.append(
            RecoveryBlocker.UNKNOWN_MODEL_OUTCOME
        )

    if tool_report.requires_reconciliation:
        blockers.append(
            RecoveryBlocker.UNKNOWN_TOOL_OUTCOME
        )

    if tool_report.failed_tools:
        blockers.append(
            RecoveryBlocker.FAILED_TOOL_REVIEW
        )

    if (
        model_report.budget.exhausted
        and next_action in {
            NextAction.CALL_MODEL,
            NextAction.EXECUTE_PENDING_TOOLS,
        }
    ):
        blockers.append(
            RecoveryBlocker.MODEL_BUDGET_EXHAUSTED
        )

    if next_action == NextAction.REVIEW_RESPONSE:
        blockers.append(
            RecoveryBlocker.RESPONSE_REVIEW_REQUIRED
        )

    return RecoveryPlan(
        run_id=run.run_id,
        run_version=run.version,
        run_status=run.status,
        owner_id=run.owner_id,
        owner_epoch=run.owner_epoch,
        lease_until=run.lease_until,
        checkpoint_id=checkpoint.checkpoint_id,
        through_seq=checkpoint.through_seq,
        inspected_at=now,
        next_action=next_action,
        blockers=tuple(blockers),
        model_report=model_report,
        tool_report=tool_report,
    )


def inspect_recovery_plan(
    store: ExecutionStore,
    run_id: UUID,
    *,
    current_config: ExecutionConfig,
    current_max_steps: int,
    workspace: str | Path,
    current_system_prompt: str,
    current_skill_digest: str | None = None,
    current_embedding_model: str | None = None,
    page_size: int = 100,
    max_events: int = 10000,
) -> RecoveryPlan:
    """inspect recovery candidates without modifying execution state."""

    if (
        not isinstance(run_id, UUID)
        or run_id.int == 0
    ):
        raise ValueError("Invalid run identifier")

    if (
        type(page_size) is not int
        or not 1 <= page_size <= 1000
    ):
        raise ValueError("Invalid event page size")

    if (
        type(max_events) is not int
        or not 1 <= max_events <= 10000
    ):
        raise ValueError("Invalid event inspection limit")

    # load persisted execution evidence
    run, checkpoint, events = _load_snapshot(
        store,
        run_id,
        page_size=page_size,
        max_events=max_events,
    )

    # validate the full model and tool history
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

    # compare original and current execution configuration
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

    # scan outside the database transaction
    verify_recovery_workspace(
        run=run,
        checkpoint=checkpoint,
        workspace=workspace,
    )

    # recheck database state after filesystem inspection
    with store.transaction():
        current_run = store.get_run(run_id)
        current_checkpoint = store.latest_checkpoint(run_id)
        current_event = store.latest_event(run_id)

        if (
            current_run != run
            or current_checkpoint != checkpoint
            or current_event != events[-1]
        ):
            raise InvalidRecoveryState(
                "execution state changed during recovery inspection"
            )

        return _assess_recovery(
            run=current_run,
            checkpoint=current_checkpoint,
            model_report=model_report,
            tool_report=tool_report,
            now=_utc_now(),
        )