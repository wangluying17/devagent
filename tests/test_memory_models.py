from datetime import datetime, timedelta, timezone
import json
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from devagent.memory.models import Checkpoint, EventType, ExecutionEvent, Run, RunStatus, Session


def make_run(**changes):
    return Run(session_id=uuid4(), task="Review runtime", workspace="workspace", **changes)


def make_checkpoint(**changes):
    return Checkpoint(run_id=uuid4(), through_seq=1, current_round=1,
                      execution_cursor="tool", configuration_fingerprint="sha256:123", **changes)


def test_identifiers_are_generated_and_validate():
    assert isinstance(Session().session_id, UUID)
    assert make_run().run_id != make_run().run_id
    with pytest.raises(ValidationError):
        Run(session_id="not-a-uuid", task="x", workspace="x")
    with pytest.raises(ValidationError):
        Run(session_id=UUID(int=0), task="x", workspace="x")


def test_timestamps_are_utc_and_have_fixed_json_precision():
    session = Session(created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                      updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert session.created_at.utcoffset() == timedelta(0)
    assert json.loads(session.to_json())["created_at"] == "2026-01-01T00:00:00.000000Z"
    with pytest.raises(ValidationError):
        Session(created_at=datetime(2026, 1, 1))
    with pytest.raises(ValidationError):
        Session(created_at=datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=1))))


def test_run_initial_state():
    run = make_run()
    assert (run.status, run.version, run.max_steps) == (RunStatus.PENDING, 0, 8)
    assert (run.attempted_model_rounds, run.completed_model_rounds, run.committed_tool_results) == (0, 0, 0)


@pytest.mark.parametrize("task,workspace", [("", "x"), ("  ", "x"), ("x", ""), ("x", "  ")])
def test_empty_task_and_workspace_rejected(task, workspace):
    with pytest.raises(ValidationError):
        Run(session_id=uuid4(), task=task, workspace=workspace)


@pytest.mark.parametrize("changes", [
    {"max_steps": 0}, {"max_steps": -1}, {"max_steps": True},
    {"attempted_model_rounds": -1}, {"completed_model_rounds": -1},
    {"committed_tool_results": -1}, {"version": -1},
    {"attempted_model_rounds": 9},
    {"attempted_model_rounds": 1, "completed_model_rounds": 2},
    {"attempted_model_rounds": "1"},
])
def test_run_invariants(changes):
    with pytest.raises(ValidationError):
        make_run(**changes)


def test_all_models_json_roundtrip():
    run = make_run()
    values = [Session(), run,
              ExecutionEvent(run_id=run.run_id, seq=1, event_type=EventType.TOOL_FINISHED,
                             tool_call_id="provider-call-1", payload={"nested": [1, True, None]}),
              make_checkpoint(committed_model_responses=[{"role": "assistant"}],
                              pending_tools=[{"id": "call_1"}],
                              committed_tool_results=[{"tool_call_id": "call_0", "content": "ok"}])]
    for value in values:
        assert type(value).from_json(value.to_json()) == value
        assert value.to_json() == value.to_json()
    assert json.loads(run.to_json())["status"] == "PENDING"
    assert json.loads(values[2].to_json())["event_type"] == "TOOL_FINISHED"


@pytest.mark.parametrize("version", [0, 2, True, "1"])
def test_unsupported_checkpoint_schema(version):
    with pytest.raises(ValidationError):
        make_checkpoint(schema_version=version)


def test_event_sequence_and_call_id_validation():
    for seq in (0, -1, True, "1"):
        with pytest.raises(ValidationError):
            ExecutionEvent(run_id=uuid4(), seq=seq, event_type=EventType.RUN_CREATED)
    with pytest.raises(ValidationError):
        ExecutionEvent(run_id=uuid4(), seq=1, event_type=EventType.TOOL_STARTED, tool_call_id=" ")


def test_mutable_inputs_and_defaults_are_isolated():
    payload = {"items": [{"x": 1}]}
    event = ExecutionEvent(run_id=uuid4(), seq=1, event_type=EventType.MODEL_FINISHED, payload=payload)
    payload["items"][0]["x"] = 2
    assert event.payload["items"][0]["x"] == 1
    first, second = Session(), Session()
    first.memory.append({"value": "local"})
    assert second.memory == []


@pytest.mark.parametrize("bad", [object(), float("nan"), float("inf"), {1: "non-string key"}, (1, 2)])
def test_json_payload_rejects_non_json_values(bad):
    with pytest.raises(ValidationError):
        ExecutionEvent(run_id=uuid4(), seq=1, event_type=EventType.MODEL_FINISHED, payload={"value": bad})
    with pytest.raises(ValidationError):
        make_checkpoint(raw_history=[{"value": bad}])


def test_unknown_fields_are_rejected_and_json_nan_is_not_valid_payload():
    with pytest.raises(ValidationError):
        make_run(api_key="example")
    event = ExecutionEvent(run_id=uuid4(), seq=1, event_type=EventType.RUN_CREATED)
    encoded = json.loads(event.to_json())
    encoded["payload"] = {"value": float("nan")}
    with pytest.raises(ValidationError):
        ExecutionEvent.from_json(json.dumps(encoded))


def test_mutated_nested_runtime_objects_cannot_be_serialized():
    event = ExecutionEvent(run_id=uuid4(), seq=1, event_type=EventType.RUN_CREATED)
    event.payload["invalid"] = datetime.now(timezone.utc)
    with pytest.raises(ValueError):
        event.to_json()
    checkpoint = make_checkpoint()
    checkpoint.raw_history.append({"bad": float("nan")})
    with pytest.raises(ValueError):
        checkpoint.to_json()


@pytest.mark.parametrize("field", ["provider", "model", "skill", "retrieval", "tool_schema_fingerprint"])
def test_execution_config_rejects_blank_identifiers(field):
    from devagent.memory.models import ExecutionConfig
    with pytest.raises(ValidationError):
        ExecutionConfig(**{field: "  "})


@pytest.mark.parametrize("field", ["retention_policy", "privacy_policy"])
def test_session_rejects_blank_policies(field):
    with pytest.raises(ValidationError):
        Session(**{field: "  "})


def test_optional_uuid_and_utc_are_validated():
    with pytest.raises(ValidationError):
        make_run(owner_id=UUID(int=0))
    with pytest.raises(ValidationError):
        make_run(lease_until=datetime(2026, 1, 1))


@pytest.mark.parametrize("serializer", [lambda value: value.to_json(),
                                       lambda value: value.model_dump_json(),
                                       lambda value: value.model_dump(mode="json")])
def test_json_entrypoints_validate_mutated_containers(serializer):
    event = ExecutionEvent(run_id=uuid4(), seq=1, event_type=EventType.RUN_CREATED)
    event.payload["datetime"] = datetime.now(timezone.utc)
    with pytest.raises(ValueError):
        serializer(event)
    checkpoint = make_checkpoint()
    checkpoint.pending_tools.append("not an object")
    with pytest.raises(ValidationError):
        serializer(checkpoint)


@pytest.mark.parametrize("serializer", [lambda cls, payload: cls.from_json(payload),
                                       lambda cls, payload: cls.model_validate_json(payload)])
def test_deserialization_requires_explicit_schema(serializer):
    checkpoint = make_checkpoint()
    payload = json.loads(checkpoint.to_json())
    del payload["schema_version"]
    with pytest.raises(ValueError, match="schema version"):
        serializer(Checkpoint, json.dumps(payload))
