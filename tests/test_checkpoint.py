from uuid import UUID, uuid4
import pytest

from devagent.memory.checkpoint import InvalidCheckpoint, configuration_fingerprint, seal_checkpoint, validate_snapshot
from devagent.memory.models import Checkpoint, RunStatus
from devagent.memory.models import (
    EventType,
    ExecutionEvent,
    Run,
)
from devagent.memory.recovery import (
    InvalidRecoveryState,
    RecoveryAction,
)
from devagent.memory.recovery_model import (
    recover_model_operations,
)
from copy import deepcopy

from devagent.memory.recovery_tools import (
    recover_tool_operations,
)

def base(**updates):
    manifest = dict(provider="fake", model="model", retrieval="none", max_steps=8,
                    token_budget=None, workspace_identifier="workspace", system_prompt_digest=None,
                    skill_digest=None, tool_schema_digest=None, embedding_model=None,
                    reserved_output_tokens=2048)
    values = dict(run_id=uuid4(), through_seq=1, checkpoint_sequence=1,
                  run_version=0, run_status=RunStatus.RUNNING, current_round=0, execution_cursor="before_model",
                  configuration_fingerprint=configuration_fingerprint(**manifest),
                  fingerprint_manifest=manifest, original_task="task",
                  original_system_prompt="system", max_steps=8, attempted_model_rounds=0,
                  completed_model_rounds=0, committed_tool_count=0,
                  raw_history=[{"role": "system", "content": "system"},
                               {"role": "user", "content": "task"}])
    return Checkpoint(**(values | updates))


def test_initial_and_model_in_flight():
    assert seal_checkpoint(base()).checksum
    snapshot = base(current_round=1, attempted_model_rounds=1,
                    execution_cursor="model_in_flight", in_flight_operation_id=uuid4())
    validate_snapshot(snapshot)


def test_tool_lifecycle_with_partial_results():
    calls = [{"id": name, "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
             for name in ("one", "two")]
    response = {"role": "assistant", "content": None, "tool_calls": calls}
    result = {"role": "tool", "tool_call_id": "one", "content": "ok"}
    op_one, op_two, model_op = uuid4(), uuid4(), uuid4()
    snapshot = base(run_status=RunStatus.WAITING_TOOL, current_round=1, attempted_model_rounds=1, completed_model_rounds=1,
                    execution_cursor="tool_in_flight", model_operation_id=model_op,
                    model_operation_ids=[str(model_op)],
                    round_metrics=[{"round_number": 1, "usage": None}],
                    in_flight_operation_id=op_two, in_flight_tool_call_id="two",
                    tool_operation_ids={"1:one": str(op_one), "1:two": str(op_two)},
                    committed_tool_count=1, committed_model_responses=[response],
                    pending_tools=[], committed_tool_results=[result],
                    raw_history=base().raw_history + [response, result])
    validate_snapshot(snapshot)
    broken = snapshot.model_copy(update={"committed_tool_results": [result, result]})
    with pytest.raises(InvalidCheckpoint):
        validate_snapshot(broken)


def test_incomplete_legacy_snapshot_not_sealable():
    with pytest.raises(InvalidCheckpoint):
        seal_checkpoint(Checkpoint(run_id=uuid4(), through_seq=1, current_round=0,
                    execution_cursor="before_model", configuration_fingerprint="x"))


@pytest.mark.parametrize("changes", [
    {"attempted_model_rounds": 9, "current_round": 9},
    {"completed_model_rounds": 1},
    {"execution_cursor": "model_in_flight"},
    {"execution_cursor": "tools_pending"},
    {"raw_history": [{"role": "system", "content": "finalization"}, {"role": "user", "content": "task"}]},
    {"pending_tools": [{"id": "invented"}]},
])
def test_invalid_cursor_or_history(changes):
    with pytest.raises(InvalidCheckpoint):
        validate_snapshot(base(**changes))


def test_tool_call_id_may_be_reused_in_another_round():
    call = {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
    answer = {"role": "assistant", "content": None, "tool_calls": [call]}
    result = {"role": "tool", "tool_call_id": "same", "content": "ok"}
    models = [uuid4(), uuid4()]
    snapshot = base(current_round=2, attempted_model_rounds=2, completed_model_rounds=2,
        execution_cursor="tool_results_committed", model_operation_id=models[-1],
        model_operation_ids=list(map(str, models)), tool_operation_ids={"1:same": str(uuid4()), "2:same": str(uuid4())},
        committed_tool_count=2, committed_model_responses=[answer, answer], committed_tool_results=[result, result],
        raw_history=base().raw_history + [answer, result, answer, result],
        round_metrics=[{"round_number": 1, "usage": None}, {"round_number": 2, "usage": None}])
    validate_snapshot(snapshot)


def test_unresolved_model_cannot_claim_before_model():
    with pytest.raises(InvalidCheckpoint):
        validate_snapshot(base(current_round=1, attempted_model_rounds=1))


def test_model_response_and_final_answer_cursors():
    op = uuid4()
    answer = {"role": "assistant", "content": "known answer"}
    common = dict(current_round=1, attempted_model_rounds=1, completed_model_rounds=1,
                  model_operation_id=op, model_operation_ids=[str(op)],
                  committed_model_responses=[answer], raw_history=base().raw_history + [answer],
                  round_metrics=[{"round_number": 1, "usage": None}])
    validate_snapshot(base(execution_cursor="model_response_committed", **common))
    validate_snapshot(base(run_status=RunStatus.COMPLETED, execution_cursor="final_answer", **common))


def test_pending_tools_and_usage_roundtrip():
    op = uuid4()
    call = {"id": "first", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
    response = {"role": "assistant", "content": None, "tool_calls": [call]}
    usage = {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9}
    cp = base(current_round=1, attempted_model_rounds=1, completed_model_rounds=1,
        execution_cursor="tools_pending", model_operation_id=op, model_operation_ids=[str(op)],
        tool_operation_ids={"1:first": str(uuid4())}, committed_model_responses=[response],
        pending_tools=[call], raw_history=base().raw_history + [response], usage=usage,
        round_metrics=[{"round_number": 1, "usage": usage}])
    assert seal_checkpoint(cp).usage == usage
    with pytest.raises(InvalidCheckpoint):
        validate_snapshot(cp.model_copy(update={"usage": None}))


@pytest.mark.parametrize("text", ["<｜｜DSML｜｜ calls>\n<｜｜DSML｜｜ invoke name=\"tool\">", "<|DSML|calls>"])
def test_final_answer_rejects_tool_protocol_text(text):
    operation = uuid4()
    answer = {"role": "assistant", "content": text}
    snapshot = base(run_status=RunStatus.COMPLETED, execution_cursor="final_answer",
        current_round=1, attempted_model_rounds=1, completed_model_rounds=1,
        model_operation_id=operation, model_operation_ids=[str(operation)],
        committed_model_responses=[answer], raw_history=base().raw_history + [answer],
        round_metrics=[{"round_number": 1, "usage": None}])
    with pytest.raises(InvalidCheckpoint):
        validate_snapshot(snapshot)


def test_final_answer_accepts_natural_language_about_dsml():
    operation = uuid4()
    answer = {"role": "assistant", "content": "DSML is a protocol name."}
    snapshot = base(run_status=RunStatus.COMPLETED, execution_cursor="final_answer",
        current_round=1, attempted_model_rounds=1, completed_model_rounds=1,
        model_operation_id=operation, model_operation_ids=[str(operation)],
        committed_model_responses=[answer], raw_history=base().raw_history + [answer],
        round_metrics=[{"round_number": 1, "usage": None}])
    validate_snapshot(snapshot)


USAGE_ONE = {
    "prompt_tokens": 7,
    "completion_tokens": 2,
    "total_tokens": 9,
}

USAGE_TWO = {
    "prompt_tokens": 11,
    "completion_tokens": 3,
    "total_tokens": 14,
}


def make_model_recovery_case(
    usages=(),
    *,
    in_flight=False,
):
    run_id = uuid4()
    checkpoint_id = uuid4()

    history = base().raw_history
    responses = []
    results = []
    metrics = []
    model_ids = []
    tool_ids = {}
    events = []

    def add_event(kind, **fields):
        events.append(
            ExecutionEvent(
                run_id=run_id,
                seq=len(events) + 1,
                event_type=kind,
                **fields,
            )
        )

    add_event(EventType.RUN_CREATED)
    add_event(EventType.RUN_STARTED)

    for number, usage in enumerate(usages, 1):
        model_op = uuid4()
        tool_op = uuid4()

        model_ids.append(str(model_op))

        add_event(
            EventType.MODEL_STARTED,
            operation_id=model_op,
            round_number=number,
        )

        add_event(
            EventType.MODEL_FINISHED,
            operation_id=model_op,
            round_number=number,
            payload={"usage": usage},
        )

        # simulate a completed read-only tool call
        call = {
            "id": "read",
            "type": "function",
            "function": {
                "name": "read_file",
                "arguments": "{}",
            },
        }

        response = {
            "role": "assistant",
            "content": None,
            "tool_calls": [call],
        }

        result = {
            "role": "tool",
            "tool_call_id": "read",
            "content": "synthetic result",
        }

        tool_ids[f"{number}:read"] = str(tool_op)

        add_event(
            EventType.TOOL_STARTED,
            operation_id=tool_op,
            round_number=number,
            tool_call_id="read",
        )

        add_event(
            EventType.TOOL_FINISHED,
            operation_id=tool_op,
            round_number=number,
            tool_call_id="read",
            payload={"outcome": "success"},
        )

        responses.append(response)
        results.append(result)

        history.extend([response, result])

        metrics.append({
            "round_number": number,
            "usage": usage,
        })

    completed = len(usages)
    attempted = completed
    pending_operation = None

    cursor = (
        "tool_results_committed"
        if completed
        else "before_model"
    )

    if in_flight:
        attempted += 1
        pending_operation = uuid4()
        cursor = "model_in_flight"

        add_event(
            EventType.MODEL_STARTED,
            operation_id=pending_operation,
            round_number=attempted,
        )

    add_event(
        EventType.CHECKPOINT_CREATED,
        payload={
            "checkpoint_id": str(checkpoint_id),
        },
    )

    checkpoint = seal_checkpoint(
        base(
            checkpoint_id=checkpoint_id,
            run_id=run_id,
            through_seq=len(events),
            checkpoint_sequence=len(events),
            current_round=attempted,
            attempted_model_rounds=attempted,
            completed_model_rounds=completed,
            execution_cursor=cursor,
            raw_history=history,
            committed_model_responses=responses,
            committed_tool_results=results,
            committed_tool_count=len(results),
            model_operation_ids=model_ids,
            model_operation_id=(
              UUID(model_ids[-1])
              if model_ids
              else None
            ),
            tool_operation_ids=tool_ids,
            in_flight_operation_id=pending_operation,
            round_metrics=metrics,
            usage=usages[-1] if usages else None,
        )
    )

    run = Run(
        run_id=run_id,
        session_id=uuid4(),
        task="task",
        workspace="workspace",
        status=RunStatus.RUNNING,
        max_steps=8,
        attempted_model_rounds=attempted,
        completed_model_rounds=completed,
        committed_tool_results=len(results),
    )

    return run, checkpoint, events


def test_model_recovery_initial():
    run, checkpoint, events = make_model_recovery_case()

    report = recover_model_operations(
        run=run,
        checkpoint=checkpoint,
        events=events,
    )

    assert report.rounds == ()
    assert report.budget.remaining_rounds == 8
    assert report.known_usage is None
    assert report.measured_rounds == 0
    assert not report.requires_reconciliation


def test_model_recovery_committed_responses():
    run, checkpoint, events = make_model_recovery_case(
        (USAGE_ONE, USAGE_TWO)
    )

    report = recover_model_operations(
        run=run,
        checkpoint=checkpoint,
        events=events,
    )

    assert len(report.rounds) == 2

    assert all(
        item.action == RecoveryAction.REUSE_RESULT
        for item in report.rounds
    )

    assert report.rounds[0].response == (
        checkpoint.committed_model_responses[0]
    )

    assert report.rounds[1].response == (
        checkpoint.committed_model_responses[1]
    )

    assert report.known_usage.prompt_tokens == 18
    assert report.known_usage.completion_tokens == 5
    assert report.known_usage.total_tokens == 23

    assert report.measured_rounds == 2
    assert report.unknown_usage_rounds == 0
    assert report.usage_complete
    assert report.budget.remaining_rounds == 6
    assert not report.requires_reconciliation


def test_model_recovery_partial_usage():
    run, checkpoint, events = make_model_recovery_case(
        (USAGE_ONE, None)
    )

    report = recover_model_operations(
        run=run,
        checkpoint=checkpoint,
        events=events,
    )

    assert report.rounds[1].usage is None

    assert report.known_usage.total_tokens == 9
    assert report.measured_rounds == 1
    assert report.unknown_usage_rounds == 1
    assert not report.usage_complete


def test_model_recovery_all_usage_unknown():
    run, checkpoint, events = make_model_recovery_case(
        (None, None)
    )

    report = recover_model_operations(
        run=run,
        checkpoint=checkpoint,
        events=events,
    )

    assert report.known_usage is None
    assert report.measured_rounds == 0
    assert report.unknown_usage_rounds == 2
    assert not report.usage_complete


@pytest.mark.parametrize(
    "usages",
    [
        (),
        (USAGE_ONE,),
    ],
)
def test_model_recovery_in_flight(usages):
    run, checkpoint, events = make_model_recovery_case(
        usages,
        in_flight=True,
    )

    report = recover_model_operations(
        run=run,
        checkpoint=checkpoint,
        events=events,
    )

    pending = report.rounds[-1]

    assert pending.action == (
        RecoveryAction.RECONCILIATION_REQUIRED
    )

    assert pending.operation_id == (
        checkpoint.in_flight_operation_id
    )

    assert pending.response is None
    assert pending.usage is None

    assert report.requires_reconciliation
    assert report.unknown_usage_rounds == 1

    assert report.budget.attempted_rounds == len(usages) + 1

    assert report.budget.remaining_rounds == (
        8 - len(usages) - 1
    )


@pytest.mark.parametrize(
    "problem",
    [
        "wrong_operation_id",
        "wrong_round_number",
        "missing_event",
        "later_event",
        "wrong_usage",
        "wrong_run_id",
    ],
)
def test_model_recovery_invalid_history(problem):
    run, checkpoint, events = make_model_recovery_case(
        (USAGE_ONE,)
    )

    index = next(
        i
        for i, event in enumerate(events)
        if event.event_type == EventType.MODEL_FINISHED
    )

    event = events[index]

    if problem == "wrong_operation_id":
        events[index] = event.model_copy(
            update={"operation_id": uuid4()}
        )

    elif problem == "wrong_round_number":
        events[index] = event.model_copy(
            update={"round_number": 2}
        )

    elif problem == "missing_event":
        events.pop(index)

    elif problem == "later_event":
        events.append(
            ExecutionEvent(
                run_id=run.run_id,
                seq=len(events) + 1,
                event_type=EventType.MODEL_STARTED,
                round_number=2,
            )
        )

    elif problem == "wrong_usage":
        events[index] = event.model_copy(
            update={
                "payload": {
                    "usage": USAGE_TWO,
                },
            }
        )

    elif problem == "wrong_run_id":
        events[index] = event.model_copy(
            update={"run_id": uuid4()}
        )

    with pytest.raises(InvalidRecoveryState):
        recover_model_operations(
            run=run,
            checkpoint=checkpoint,
            events=events,
        )


def test_model_recovery_failed_operation():
    run, checkpoint, events = make_model_recovery_case(
        (USAGE_ONE,)
    )

    index = next(
        i
        for i, event in enumerate(events)
        if event.event_type == EventType.MODEL_FINISHED
    )

    events[index] = events[index].model_copy(
        update={
            "event_type": EventType.MODEL_FAILED,
        }
    )

    with pytest.raises(
        InvalidRecoveryState,
        match="requires reconciliation",
    ):
        recover_model_operations(
            run=run,
            checkpoint=checkpoint,
            events=events,
        )


def test_model_recovery_response_isolation():
    run, checkpoint, events = make_model_recovery_case(
        (USAGE_ONE,)
    )

    report = recover_model_operations(
        run=run,
        checkpoint=checkpoint,
        events=events,
    )

    report.rounds[0].response["content"] = "changed"

    assert (
        checkpoint.committed_model_responses[0]["content"]
        is None
    )


def make_tool_recovery_case(*, in_flight=False):
    run, checkpoint, events = make_model_recovery_case(
        (USAGE_ONE,)
    )

    write_call = {
        "id": "write",
        "type": "function",
        "function": {
            "name": "write_file",
            "arguments": "{}",
        },
    }

    test_call = {
        "id": "test",
        "type": "function",
        "function": {
            "name": "run_tests",
            "arguments": "{}",
        },
    }

    write_op = uuid4()
    test_op = uuid4()

    response = deepcopy(
        checkpoint.committed_model_responses[0]
    )

    response["tool_calls"].extend([
        write_call,
        test_call,
    ])

    history = deepcopy(checkpoint.raw_history)
    history[2] = response

    tool_ids = {
        **checkpoint.tool_operation_ids,
        "1:write": str(write_op),
        "1:test": str(test_op),
    }

    cursor = "tools_pending"
    pending = [write_call, test_call]
    operation_id = None
    call_id = None

    if in_flight:
        cursor = "tool_in_flight"
        pending = [test_call]

        operation_id = write_op
        call_id = "write"

        run = run.model_copy(
            update={
                "status": RunStatus.WAITING_TOOL,
            }
        )

        events.insert(
            -1,
            ExecutionEvent(
                run_id=run.run_id,
                seq=1,
                event_type=EventType.TOOL_STARTED,
                operation_id=write_op,
                round_number=1,
                tool_call_id="write",
            ),
        )

    events = [
        event.model_copy(update={"seq": index})
        for index, event in enumerate(events, 1)
    ]

    checkpoint = seal_checkpoint(
        checkpoint.model_copy(
            update={
                "checksum": None,
                "through_seq": len(events),
                "checkpoint_sequence": len(events),
                "run_status": run.status,
                "execution_cursor": cursor,
                "raw_history": history,
                "committed_model_responses": [response],
                "pending_tools": pending,
                "tool_operation_ids": tool_ids,
                "in_flight_operation_id": operation_id,
                "in_flight_tool_call_id": call_id,
            }
        )
    )

    return run, checkpoint, events


def test_tool_recovery_initial():
    run, checkpoint, events = make_model_recovery_case()

    report = recover_tool_operations(
        run=run,
        checkpoint=checkpoint,
        events=events,
    )

    assert report.tools == ()
    assert report.pending_tools == ()
    assert report.reusable_tools == ()
    assert not report.requires_review


def test_tool_recovery_across_rounds():
    run, checkpoint, events = make_model_recovery_case(
        (USAGE_ONE, USAGE_TWO)
    )

    report = recover_tool_operations(
        run=run,
        checkpoint=checkpoint,
        events=events,
    )

    assert len(report.tools) == 2
    assert len(report.reusable_tools) == 2

    first, second = report.tools

    assert first.key == "1:read"
    assert second.key == "2:read"

    assert first.operation_id != second.operation_id

    assert first.tool_call_id == second.tool_call_id

    assert not report.requires_review


def test_tool_recovery_pending():
    run, checkpoint, events = make_tool_recovery_case()

    report = recover_tool_operations(
        run=run,
        checkpoint=checkpoint,
        events=events,
    )

    assert len(report.tools) == 3

    assert [
        tool.key
        for tool in report.pending_tools
    ] == [
        "1:write",
        "1:test",
    ]

    assert len(report.reusable_tools) == 1

    assert report.reusable_tools[0].key == "1:read"

    assert all(
        tool.result is None
        for tool in report.pending_tools
    )

    assert not report.requires_review


def test_tool_recovery_in_flight():
    run, checkpoint, events = make_tool_recovery_case(
        in_flight=True
    )

    report = recover_tool_operations(
        run=run,
        checkpoint=checkpoint,
        events=events,
    )

    assert len(report.reusable_tools) == 1
    assert len(report.pending_tools) == 1
    assert len(report.unresolved_tools) == 1

    unresolved = report.unresolved_tools[0]

    assert unresolved.key == "1:write"
    assert unresolved.result is None

    assert unresolved.operation_id == (
        checkpoint.in_flight_operation_id
    )

    assert unresolved.action == (
        RecoveryAction.RECONCILIATION_REQUIRED
    )

    assert report.pending_tools[0].key == "1:test"

    assert report.requires_reconciliation
    assert report.requires_review


@pytest.mark.parametrize(
    ("event_type", "payload", "expected_action"),
    [
        (
            EventType.TOOL_FINISHED,
            {"outcome": "unknown"},
            RecoveryAction.RECONCILIATION_REQUIRED,
        ),
        (
            EventType.TOOL_FINISHED,
            {},
            RecoveryAction.RECONCILIATION_REQUIRED,
        ),
        (
            EventType.TOOL_FAILED,
            {"outcome": "error"},
            RecoveryAction.REVIEW_FAILURE,
        ),
    ],
)
def test_tool_recovery_uncertain_terminal(
    event_type,
    payload,
    expected_action,
):
    run, checkpoint, events = make_model_recovery_case(
        (USAGE_ONE,)
    )

    index = next(
        index
        for index, event in enumerate(events)
        if event.event_type == EventType.TOOL_FINISHED
    )

    events[index] = events[index].model_copy(
        update={
            "event_type": event_type,
            "payload": payload,
        }
    )

    report = recover_tool_operations(
        run=run,
        checkpoint=checkpoint,
        events=events,
    )

    assert report.tools[0].action == expected_action

    assert report.tools[0].result is not None
    assert report.reusable_tools == ()
    assert report.requires_review

    assert report.requires_reconciliation == (
        expected_action
        == RecoveryAction.RECONCILIATION_REQUIRED
    )


@pytest.mark.parametrize(
    "problem",
    [
        "wrong_operation_id",
        "wrong_round_number",
        "wrong_tool_call_id",
        "wrong_event_order",
        "missing_start",
        "missing_finish",
        "pending_tool_started",
    ],
)
def test_tool_recovery_invalid_history(problem):
    run, checkpoint, events = make_tool_recovery_case()

    start_index = next(
        index
        for index, event in enumerate(events)
        if event.event_type == EventType.TOOL_STARTED
    )

    finish_index = next(
        index
        for index, event in enumerate(events)
        if event.event_type == EventType.TOOL_FINISHED
    )

    if problem == "wrong_operation_id":
        events[finish_index] = events[
            finish_index
        ].model_copy(
            update={"operation_id": uuid4()}
        )

    elif problem == "wrong_round_number":
        events[finish_index] = events[
            finish_index
        ].model_copy(
            update={"round_number": 2}
        )

    elif problem == "wrong_tool_call_id":
        events[finish_index] = events[
            finish_index
        ].model_copy(
            update={"tool_call_id": "different"}
        )

    elif problem == "wrong_event_order":
        model_index = next(
            index
            for index, event in enumerate(events)
            if event.event_type == EventType.MODEL_FINISHED
        )

        events[model_index], events[start_index] = (
            events[start_index],
            events[model_index],
        )

    elif problem == "missing_start":
        events.pop(start_index)

    elif problem == "missing_finish":
        events.pop(finish_index)

    elif problem == "pending_tool_started":
        events.insert(
            -1,
            ExecutionEvent(
                run_id=run.run_id,
                seq=1,
                event_type=EventType.TOOL_STARTED,
                round_number=1,
                tool_call_id="write",
                operation_id=UUID(
                    checkpoint.tool_operation_ids["1:write"]
                ),
            ),
        )

    # preserve the event sequence to test semantic errors
    events = [
        event.model_copy(update={"seq": index})
        for index, event in enumerate(events, 1)
    ]

    checkpoint = seal_checkpoint(
        checkpoint.model_copy(
            update={
                "checksum": None,
                "through_seq": len(events),
                "checkpoint_sequence": len(events),
            }
        )
    )

    with pytest.raises(InvalidRecoveryState):
        recover_tool_operations(
            run=run,
            checkpoint=checkpoint,
            events=events,
        )


def test_tool_recovery_wrong_committed_count():
    run, checkpoint, events = make_model_recovery_case(
        (USAGE_ONE,)
    )

    run = run.model_copy(
        update={
            "committed_tool_results": 0,
        }
    )

    with pytest.raises(
        InvalidRecoveryState,
        match="committed tool count",
    ):
        recover_tool_operations(
            run=run,
            checkpoint=checkpoint,
            events=events,
        )


def test_tool_recovery_data_isolation():
    run, checkpoint, events = make_model_recovery_case(
        (USAGE_ONE,)
    )

    report = recover_tool_operations(
        run=run,
        checkpoint=checkpoint,
        events=events,
    )

    recovered = report.reusable_tools[0]

    recovered.call["function"]["name"] = "changed"
    recovered.result["content"] = "changed"

    original_call = (
        checkpoint.committed_model_responses[0]
        ["tool_calls"][0]
    )

    assert original_call["function"]["name"] == "read_file"

    assert (
        checkpoint.committed_tool_results[0]["content"]
        == "synthetic result"
    )