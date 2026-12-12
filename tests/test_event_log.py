"""Offline tests for ordered event persistence and lifecycle validation."""

from datetime import datetime, timedelta, timezone
import sqlite3
from uuid import uuid4

import pytest

from devagent.memory.models import EventType, ExecutionEvent, Run, RunStatus, Session
from devagent.memory.sqlite_store import SQLiteStore
from devagent.memory.store import CorruptedRecord, DuplicateRecord, InvalidEvent, RecordNotFound
from devagent.runtime.state import transition_run


def event(run, kind, *, operation_id=None, round_number=None, tool_call_id=None,
          payload=None, event_id=None):
    kwargs = dict(run_id=run.run_id, seq=1, event_type=kind, round_number=round_number,
                  tool_call_id=tool_call_id, payload=payload or {})
    if operation_id is not None:
        kwargs["operation_id"] = operation_id
    if event_id is not None:
        kwargs["event_id"] = event_id
    return ExecutionEvent(**kwargs)


def created(store):
    session = Session()
    store.create_session(session)
    run = Run(session_id=session.session_id, task="inspect", workspace="workspace")
    item = store.create_run_with_event(run, event(run, EventType.RUN_CREATED))
    owner = uuid4()
    owned = store.acquire_run(run.run_id, 0, owner, datetime.now(timezone.utc) + timedelta(minutes=2))
    return owned, owner, item


def start(store):
    run, owner, item = created(store)
    target = transition_run(run, RunStatus.RUNNING)
    running, started = store.transition_run_with_event(
        target, run.version, owner, run.owner_epoch, event(run, EventType.RUN_STARTED)
    )
    return running, owner, item, started


def append(store, run, owner, kind, **kwargs):
    return store.append_event(event(run, kind, **kwargs), owner, run.owner_epoch)


def test_create_start_model_and_reopen_round_trip(tmp_path):
    path = tmp_path / "state.db"
    with SQLiteStore(path) as store:
        run, owner, created_event, started = start(store)
        op = uuid4()
        first = append(store, run, owner, EventType.MODEL_STARTED, operation_id=op,
                       round_number=1, payload={"provider": "fake", "model": "offline"})
        second = append(store, run, owner, EventType.MODEL_FINISHED, operation_id=op,
                        round_number=1, payload={"usage": None})
        assert [created_event.seq, started.seq, first.seq, second.seq] == [1, 2, 3, 4]
        assert second.payload["usage"] is None
        assert second.timestamp.tzinfo is not None
        assert second.timestamp.utcoffset() == timedelta(0)
        assert store.get_event(second.event_id) == second
        assert store.latest_event(run.run_id) == second
    with SQLiteStore(path) as store:
        assert store.get_event(second.event_id) == second
        assert [x.event_id for x in store.list_events(run.run_id)] == [
            created_event.event_id, started.event_id, first.event_id, second.event_id
        ]


def test_event_sequences_are_per_run_and_pagination_is_stable(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, _, _ = start(store)
        other, _, other_created, other_started = start(store)
        assert (other_created.seq, other_started.seq) == (1, 2)
        for n in range(1, 4):
            op = uuid4()
            append(store, run, owner, EventType.MODEL_STARTED, operation_id=op, round_number=n)
            append(store, run, owner, EventType.MODEL_FINISHED, operation_id=op, round_number=n)
        seen = []
        cursor = 0
        while True:
            page = store.list_events(run.run_id, after_sequence=cursor, limit=2)
            if not page:
                break
            seen.extend(x.seq for x in page)
            cursor = page[-1].seq
        assert seen == list(range(1, 9))
        assert [e.seq for e in store.list_events(other.run_id)] == [1, 2]


def test_empty_history_and_missing_records_are_distinct(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        session = Session()
        store.create_session(session)
        run = Run(session_id=session.session_id, task="inspect", workspace="workspace")
        store.create_run(run)
        assert store.list_events(run.run_id) == []
        assert store.latest_event(run.run_id) is None
        with pytest.raises(RecordNotFound):
            store.list_events(uuid4())
        with pytest.raises(RecordNotFound):
            store.latest_event(uuid4())
        with pytest.raises(RecordNotFound):
            store.get_event(uuid4())


@pytest.mark.parametrize("kwargs", [
    {"after_sequence": -1}, {"after_sequence": True}, {"after_sequence": "0"},
    {"limit": 0}, {"limit": -1}, {"limit": True}, {"limit": 1000000},
])
def test_pagination_rejects_invalid_values(tmp_path, kwargs):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, _, _ = created(store)
        with pytest.raises((TypeError, ValueError)):
            store.list_events(run.run_id, **kwargs)


def test_duplicate_event_id_is_rejected_for_identical_and_different_payload(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, _, _ = start(store)
        original = append(store, run, owner, EventType.MODEL_STARTED, round_number=1, operation_id=uuid4())
        with pytest.raises(DuplicateRecord):
            store.append_event(original, owner, run.owner_epoch)
        altered = original.model_copy(update={"payload": {"model": "different"}})
        with pytest.raises(DuplicateRecord):
            store.append_event(altered, owner, run.owner_epoch)
        assert store.get_event(original.event_id) == original


def test_model_completion_requires_matching_start_and_is_unique(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, _, _ = start(store)
        op = uuid4()
        with pytest.raises(InvalidEvent):
            append(store, run, owner, EventType.MODEL_FINISHED, round_number=1, operation_id=op)
        append(store, run, owner, EventType.MODEL_STARTED, round_number=1, operation_id=op)
        with pytest.raises(InvalidEvent):
            append(store, run, owner, EventType.MODEL_FINISHED, round_number=2, operation_id=op)
        append(store, run, owner, EventType.MODEL_FINISHED, round_number=1, operation_id=op)
        with pytest.raises(InvalidEvent):
            append(store, run, owner, EventType.MODEL_FINISHED, round_number=1, operation_id=op)


def test_tool_calls_require_matching_correlations(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, _, _ = start(store)
        op = uuid4()
        waiting = transition_run(run, RunStatus.WAITING_TOOL)
        waiting, _ = store.transition_run_with_event(
            waiting, run.version, owner, run.owner_epoch,
            event(run, EventType.TOOL_STARTED, operation_id=op, round_number=1,
                  tool_call_id="call-1", payload={"tool_name": "read_file"}),
        )
        running = transition_run(waiting, RunStatus.RUNNING)
        with pytest.raises(InvalidEvent):
            store.transition_run_with_event(
                running, waiting.version, owner, waiting.owner_epoch,
                event(run, EventType.TOOL_FINISHED, operation_id=op, round_number=1,
                      tool_call_id="other-call", payload={"outcome": "success"}),
            )
        running, _ = store.transition_run_with_event(
            running, waiting.version, owner, waiting.owner_epoch,
            event(run, EventType.TOOL_FINISHED, operation_id=op, round_number=1,
                  tool_call_id="call-1", payload={"outcome": "success", "result_bytes": 10}),
        )
        assert running.status is RunStatus.RUNNING


def test_disallowed_payload_does_not_leak_in_error(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, _, _ = start(store)
        private_marker = "PRIVATE_DOCUMENT_CONTENT"
        bad = event(run, EventType.MODEL_STARTED, operation_id=uuid4(), round_number=1,
                    payload={"prompt": private_marker})
        with pytest.raises(InvalidEvent) as error:
            store.append_event(bad, owner, run.owner_epoch)
        assert private_marker not in str(error.value)
        assert len(store.list_events(run.run_id)) == 2


def test_corrupt_or_mismatched_event_data_is_rejected(tmp_path):
    path = tmp_path / "state.db"
    with SQLiteStore(path) as store:
        run, owner, _, _ = start(store)
        item = append(store, run, owner, EventType.MODEL_STARTED, operation_id=uuid4(), round_number=1)
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA ignore_check_constraints = ON")
        db.execute("UPDATE execution_events SET data = ? WHERE event_id = ?", ("{", str(item.event_id)))
    with SQLiteStore(path) as store:
        with pytest.raises(CorruptedRecord):
            store.get_event(item.event_id)
        with pytest.raises(CorruptedRecord):
            store.list_events(run.run_id)


def test_two_tools_have_independent_call_ids(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, _, _ = start(store)
        for index in (1, 2):
            op = uuid4()
            call = f"call-{index}"
            waiting, _ = store.transition_run_with_event(
                transition_run(run, RunStatus.WAITING_TOOL), run.version, owner, run.owner_epoch,
                event(run, EventType.TOOL_STARTED, operation_id=op, round_number=1,
                      tool_call_id=call, payload={"tool_name": "read_file"}),
            )
            run, _ = store.transition_run_with_event(
                transition_run(waiting, RunStatus.RUNNING), waiting.version, owner, waiting.owner_epoch,
                event(run, EventType.TOOL_FINISHED, operation_id=op, round_number=1,
                      tool_call_id=call, payload={"outcome": "success"}),
            )
        calls = [item.tool_call_id for item in store.list_events(run.run_id)
                 if item.event_type == EventType.TOOL_FINISHED]
        assert calls == ["call-1", "call-2"]


def test_terminal_run_rejects_new_model_events(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, _, _ = start(store)
        finished, _ = store.transition_run_with_event(
            transition_run(run, RunStatus.COMPLETED), run.version, owner, run.owner_epoch,
            event(run, EventType.RUN_COMPLETED),
        )
        with pytest.raises(InvalidEvent):
            append(store, finished, owner, EventType.MODEL_STARTED,
                   operation_id=uuid4(), round_number=1)
        assert store.get_run(run.run_id).status is RunStatus.COMPLETED


def test_direct_append_cannot_create_lifecycle_transition(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, _, _ = start(store)
        with pytest.raises(InvalidEvent):
            append(store, run, owner, EventType.RUN_COMPLETED)
        assert store.get_run(run.run_id).status is RunStatus.RUNNING


def test_unapproved_tool_arguments_and_unsafe_path_are_rejected(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, _, _ = start(store)
        waiting = transition_run(run, RunStatus.WAITING_TOOL)
        for payload in (
            {"tool_name": "read_file", "arguments": "PRIVATE_ARGUMENTS"},
            {"tool_name": "read_file", "path": "../outside"},
            {"tool_name": "read_file", "path": "/outside"},
        ):
            with pytest.raises(InvalidEvent) as error:
                store.transition_run_with_event(
                    waiting, run.version, owner, run.owner_epoch,
                    event(run, EventType.TOOL_STARTED, operation_id=uuid4(), round_number=1,
                          tool_call_id="call-1", payload=payload),
                )
            assert "PRIVATE_ARGUMENTS" not in str(error.value)
        assert store.get_run(run.run_id) == run


def test_event_projection_mismatch_detected(tmp_path):
    path = tmp_path / "state.db"
    with SQLiteStore(path) as store:
        run, owner, _, _ = start(store)
        item = append(store, run, owner, EventType.MODEL_STARTED, operation_id=uuid4(), round_number=1)
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA ignore_check_constraints = ON")
        db.execute("UPDATE execution_events SET data = json_set(data, '$.seq', 999) WHERE event_id = ?",
                   (str(item.event_id),))
    with SQLiteStore(path) as store:
        with pytest.raises(CorruptedRecord):
            store.get_event(item.event_id)


@pytest.mark.parametrize("call_id", ["bad\ncall", "x" * 129])
def test_tool_call_id_rejects_control_characters_and_oversize(tmp_path, call_id):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, _, _ = start(store)
        with pytest.raises(InvalidEvent):
            store.transition_run_with_event(
                transition_run(run, RunStatus.WAITING_TOOL), run.version, owner, run.owner_epoch,
                event(run, EventType.TOOL_STARTED, operation_id=uuid4(), round_number=1,
                      tool_call_id=call_id, payload={"tool_name": "read_file"}),
            )


def test_round_exceeding_max_steps_is_rejected(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, _, _ = start(store)
        with pytest.raises(InvalidEvent):
            append(store, run, owner, EventType.MODEL_STARTED,
                   operation_id=uuid4(), round_number=run.max_steps + 1)


def test_model_success_then_failure_same_operation_is_rejected(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, _, _ = start(store)
        op = uuid4()
        append(store, run, owner, EventType.MODEL_STARTED, operation_id=op, round_number=1)
        append(store, run, owner, EventType.MODEL_FINISHED, operation_id=op, round_number=1)
        with pytest.raises(InvalidEvent):
            append(store, run, owner, EventType.MODEL_FAILED, operation_id=op, round_number=1)


def test_operation_id_cannot_be_reused_for_model_and_tool(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, _, _ = start(store)
        op = uuid4()
        append(store, run, owner, EventType.MODEL_STARTED, operation_id=op, round_number=1)
        append(store, run, owner, EventType.MODEL_FINISHED, operation_id=op, round_number=1)
        with pytest.raises(InvalidEvent):
            store.transition_run_with_event(
                transition_run(run, RunStatus.WAITING_TOOL), run.version, owner, run.owner_epoch,
                event(run, EventType.TOOL_STARTED, operation_id=op, round_number=1,
                      tool_call_id="call-1", payload={"tool_name": "read_file"}),
            )


def test_control_character_in_path_is_rejected(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, _, _ = start(store)
        with pytest.raises(InvalidEvent):
            store.transition_run_with_event(
                transition_run(run, RunStatus.WAITING_TOOL), run.version, owner, run.owner_epoch,
                event(run, EventType.TOOL_STARTED, operation_id=uuid4(), round_number=1,
                      tool_call_id="call-1", payload={"tool_name": "read_file", "path": "ok\nname"}),
            )


def test_run_completed_rejected_while_model_is_in_flight(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, _, _ = start(store)
        append(store, run, owner, EventType.MODEL_STARTED, operation_id=uuid4(), round_number=1)
        with pytest.raises(InvalidEvent):
            store.transition_run_with_event(
                transition_run(run, RunStatus.COMPLETED), run.version, owner, run.owner_epoch,
                event(run, EventType.RUN_COMPLETED),
            )
        assert store.get_run(run.run_id) == run


@pytest.mark.parametrize("destination,kind", [
    (RunStatus.FAILED, EventType.RUN_FAILED),
    (RunStatus.INTERRUPTED, EventType.RUN_INTERRUPTED),
])
def test_failure_or_interruption_preserves_unknown_inflight_result(tmp_path, destination, kind):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, _, _ = start(store)
        started = append(store, run, owner, EventType.MODEL_STARTED, operation_id=uuid4(), round_number=1)
        updated, _ = store.transition_run_with_event(
            transition_run(run, destination), run.version, owner, run.owner_epoch, event(run, kind),
        )
        assert updated.status is destination
        events = store.list_events(run.run_id)
        assert started in events
        assert not any(item.event_type in (EventType.MODEL_FINISHED, EventType.MODEL_FAILED) for item in events)


def test_raw_run_update_cannot_bypass_event_history_consistency(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, _ = created(store)
        running = transition_run(run, RunStatus.RUNNING)
        store.update_run(running, run.version, owner, run.owner_epoch)
        with pytest.raises(InvalidEvent):
            append(store, running, owner, EventType.MODEL_STARTED,
                   operation_id=uuid4(), round_number=1)
        with pytest.raises(InvalidEvent):
            store.transition_run_with_event(
                transition_run(running, RunStatus.COMPLETED), running.version, owner,
                running.owner_epoch, event(running, EventType.RUN_COMPLETED),
            )
        assert [item.event_type for item in store.list_events(run.run_id)] == [EventType.RUN_CREATED]


def test_tool_failure_cannot_claim_success(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, _, _ = start(store)
        op = uuid4()
        waiting, _ = store.transition_run_with_event(
            transition_run(run, RunStatus.WAITING_TOOL), run.version, owner, run.owner_epoch,
            event(run, EventType.TOOL_STARTED, operation_id=op, round_number=1,
                  tool_call_id="call-1", payload={"tool_name": "read_file"}),
        )
        with pytest.raises(InvalidEvent):
            store.transition_run_with_event(
                transition_run(waiting, RunStatus.RUNNING), waiting.version, owner,
                waiting.owner_epoch,
                event(run, EventType.TOOL_FAILED, operation_id=op, round_number=1,
                      tool_call_id="call-1", payload={"outcome": "success"}),
            )
        assert store.get_run(run.run_id) == waiting


def test_model_started_cannot_report_future_usage(tmp_path):
    with SQLiteStore(tmp_path / "state.db") as store:
        run, owner, _, _ = start(store)
        with pytest.raises(InvalidEvent):
            append(store, run, owner, EventType.MODEL_STARTED, operation_id=uuid4(),
                   round_number=1, payload={"usage": {"prompt_tokens": 1,
                                                       "completion_tokens": 1,
                                                       "total_tokens": 2}})
