from uuid import uuid4

import pytest

from devagent.memory.checkpoint import InvalidCheckpoint, configuration_fingerprint, seal_checkpoint, validate_snapshot
from devagent.memory.models import Checkpoint, RunStatus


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
