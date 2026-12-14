from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from uuid import UUID

from devagent.memory.models import (
    Checkpoint,
    EventType,
    ExecutionEvent,
    Run,
)
from devagent.memory.recovery import (
    InvalidRecoveryState,
    OperationOutcome,
    RecoveryAction,
    classify_operation,
)
from devagent.memory.recovery_model import (
    recover_model_operations,
)


@dataclass(frozen=True)
class RecoveredToolCall:
    round_number: int
    tool_call_id: str
    operation_id: UUID
    action: RecoveryAction

    call: dict = field(repr=False)

    result: dict | None = field(
        default=None,
        repr=False,
    )

    @property
    def key(self) -> str:
        return f"{self.round_number}:{self.tool_call_id}"


@dataclass(frozen=True)
class ToolRecoveryReport:
    tools: tuple[RecoveredToolCall, ...]

    @property
    def pending_tools(self) -> tuple[RecoveredToolCall, ...]:
        return tuple(
            tool
            for tool in self.tools
            if tool.action == RecoveryAction.PENDING
        )

    @property
    def reusable_tools(self) -> tuple[RecoveredToolCall, ...]:
        return tuple(
            tool
            for tool in self.tools
            if tool.action == RecoveryAction.REUSE_RESULT
        )

    @property
    def failed_tools(self) -> tuple[RecoveredToolCall, ...]:
        return tuple(
            tool
            for tool in self.tools
            if tool.action == RecoveryAction.REVIEW_FAILURE
        )

    @property
    def unresolved_tools(self) -> tuple[RecoveredToolCall, ...]:
        return tuple(
            tool
            for tool in self.tools
            if tool.action
            == RecoveryAction.RECONCILIATION_REQUIRED
        )

    @property
    def requires_reconciliation(self) -> bool:
        return bool(self.unresolved_tools)

    @property
    def requires_review(self) -> bool:
        return bool(
            self.failed_tools or self.unresolved_tools
        )


_MODEL_EVENTS = {
    EventType.MODEL_STARTED,
    EventType.MODEL_FINISHED,
    EventType.MODEL_FAILED,
}

_TOOL_TERMINAL_EVENTS = {
    EventType.TOOL_FINISHED,
    EventType.TOOL_FAILED,
}

_OPERATION_EVENTS = (
    _MODEL_EVENTS
    | _TOOL_TERMINAL_EVENTS
    | {EventType.TOOL_STARTED}
)


def _event_signature(event: ExecutionEvent) -> tuple:
    # correlate each event with its exact operation
    return (
        event.event_type,
        event.round_number,
        event.operation_id,
        event.tool_call_id,
    )


def recover_tool_operations(
    *,
    run: Run,
    checkpoint: Checkpoint,
    events: Sequence[ExecutionEvent],
) -> ToolRecoveryReport:
    """recover tool states without executing external operations."""

    # verify the checkpoint and model event history first
    recover_model_operations(
        run=run,
        checkpoint=checkpoint,
        events=events,
    )

    if (
        checkpoint.committed_tool_count
        != run.committed_tool_results
    ):
        raise InvalidRecoveryState(
            "checkpoint does not match committed tool count"
        )

    # index terminal tool events by operation id
    terminal_events = {
        event.operation_id: event
        for event in events
        if event.event_type in _TOOL_TERMINAL_EVENTS
    }

    calls = {}
    results = {}
    expected = []
    active_round = 0

    # reconstruct the expected operation timeline
    for message in checkpoint.raw_history[2:]:

        if message["role"] == "assistant":
            active_round += 1

            model_op = UUID(
                checkpoint.model_operation_ids[
                    active_round - 1
                ]
            )

            expected.extend([
                (
                    EventType.MODEL_STARTED,
                    active_round,
                    model_op,
                    None,
                ),
                (
                    EventType.MODEL_FINISHED,
                    active_round,
                    model_op,
                    None,
                ),
            ])

            for call in message.get("tool_calls", []):
                key = f"{active_round}:{call['id']}"

                calls[key] = (
                    active_round,
                    call,
                )

        elif message["role"] == "tool":
            call_id = message["tool_call_id"]
            key = f"{active_round}:{call_id}"

            operation_id = UUID(
                checkpoint.tool_operation_ids[key]
            )

            terminal = terminal_events.get(operation_id)

            if terminal is None:
                raise InvalidRecoveryState(
                    "tool result is missing terminal event"
                )

            expected.extend([
                (
                    EventType.TOOL_STARTED,
                    active_round,
                    operation_id,
                    call_id,
                ),
                (
                    terminal.event_type,
                    active_round,
                    operation_id,
                    call_id,
                ),
            ])

            results[key] = message

    in_flight_key = None

    if checkpoint.execution_cursor == "tool_in_flight":
        in_flight_key = (
            f"{active_round}:"
            f"{checkpoint.in_flight_tool_call_id}"
        )

        expected.append((
            EventType.TOOL_STARTED,
            active_round,
            checkpoint.in_flight_operation_id,
            checkpoint.in_flight_tool_call_id,
        ))

    elif checkpoint.execution_cursor == "model_in_flight":
        expected.append((
            EventType.MODEL_STARTED,
            checkpoint.attempted_model_rounds,
            checkpoint.in_flight_operation_id,
            None,
        ))

    # compare model and tool events in execution order
    actual = [
        _event_signature(event)
        for event in events
        if event.event_type in _OPERATION_EVENTS
    ]

    if actual != expected:
        raise InvalidRecoveryState(
            "tool operation history does not match checkpoint"
        )

    recovered = []

    for key, (number, call) in calls.items():

        operation_id = UUID(
            checkpoint.tool_operation_ids[key]
        )

        result = results.get(key)

        if result is not None:
            terminal = terminal_events[operation_id]

            if terminal.event_type == EventType.TOOL_FAILED:
                action = classify_operation(
                    started=True,
                    outcome=OperationOutcome.COMMITTED_FAILURE,
                )

            elif terminal.payload.get("outcome") == "success":
                action = classify_operation(
                    started=True,
                    outcome=OperationOutcome.COMMITTED_RESULT,
                )

            else:
                # a terminal record does not prove external success
                action = (
                    RecoveryAction.RECONCILIATION_REQUIRED
                )

        elif key == in_flight_key:
            action = classify_operation(
                started=True,
                outcome=OperationOutcome.NO_RESULT,
            )

        else:
            action = classify_operation(
                started=False,
                outcome=OperationOutcome.NO_RESULT,
            )

        recovered.append(
            RecoveredToolCall(
                round_number=number,
                tool_call_id=call["id"],
                operation_id=operation_id,
                action=action,
                call=deepcopy(call),
                result=deepcopy(result),
            )
        )

    return ToolRecoveryReport(
        tools=tuple(recovered),
    )