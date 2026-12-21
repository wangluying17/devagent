
import asyncio
import csv
import json
import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

import scripts.eval_service as evaluation

from scripts.eval_service import (
    evaluate_trial,
    latency_summary,
    parse_sse,
    summarize,
)


@pytest.fixture
def dist(tmp_path):
    directory = tmp_path / "dist"

    (directory / "assets").mkdir(
        parents=True
    )

    (
        directory / "index.html"
    ).write_text(
        "<html><body>DevAgent</body></html>",
        encoding="utf-8",
    )

    (
        directory / "assets" / "app.js"
    ).write_text(
        "console.log('devagent');",
        encoding="utf-8",
    )

    return directory


@pytest.mark.parametrize(
    "scenario",
    ["approve", "deny", "cancel"],
)
def test_service_workflow(dist, scenario):
    result = evaluate_trial(
        dist,
        scenario,
    )

    assert result["passed"] is True
    assert result["source_unchanged"] is True
    assert result["sse_replay_verified"] is True

    assert result["event_count"] > 0
    assert result["create_ms"] >= 0
    assert result["workflow_ms"] >= 0


def test_sse_parser():
    raw = (
        ": heartbeat\n\n"
        "id: 1\n"
        "event: task_created\n"
        'data: {"status":"pending"}\n\n'
        "id: 2\n"
        "event: task_completed\n"
        'data: {"status":"completed"}\n\n'
    )

    events = parse_sse(raw)

    assert len(events) == 2
    assert events[0]["id"] == 1
    assert events[1]["id"] == 2

    assert events[1]["data"] == {
        "status": "completed",
    }


def test_sse_multiline_data():
    raw = (
        "id: 1\n"
        "event: task_created\n"
        'data: {"status":\n'
        'data: "pending"}\n\n'
    )

    events = parse_sse(raw)

    assert events[0]["data"] == {
        "status": "pending",
    }


def test_sse_incomplete_frame_rejected():
    with pytest.raises(RuntimeError):
        parse_sse(
            'id: 1\ndata: {"status":"pending"}'
        )


def test_latency_summary():
    result = latency_summary(
        [1, 2, 3, 4, 5]
    )

    assert result["mean"] == 3
    assert result["p50"] == 3
    assert result["p95"] == 5


def test_empty_latency_summary():
    assert latency_summary([]) == {
        "mean": None,
        "p50": None,
        "p95": None,
    }


def test_summary_preserves_failed_runs():
    records = [
        {
            "scenario": "approve",
            "passed": True,
            "create_ms": 10,
            "workflow_ms": 20,
            "source_unchanged": True,
            "sse_replay_verified": True,
        },
        {
            "scenario": "deny",
            "passed": False,
        },
    ]

    result = summarize(records)

    assert result["total_runs"] == 2
    assert result["passed_runs"] == 1
    assert result["failed_runs"] == 1
    assert result["workflow_success_rate"] == 0.5

    assert result["latency_sample_count"] == 1

    assert result["scenario_results"]["deny"] == {
        "total": 1,
        "passed": 0,
        "workflow_latency_ms": {
            "mean": None,
            "p50": None,
            "p95": None,
        },
    }


def test_empty_summary():
    result = summarize([])

    assert result["total_runs"] == 0
    assert result["workflow_success_rate"] is None


@pytest.mark.parametrize("size, expected", [(1, 1), (20, 19), (21, 20), (100, 95)])
def test_p95_uses_nearest_rank(size, expected):
    assert latency_summary(list(range(1, size + 1)))["p95"] == expected


def test_failed_latency_never_included():
    result = summarize([
        {"scenario": "approve", "passed": True, "create_ms": 4,
         "workflow_ms": 10, "source_unchanged": True, "sse_replay_verified": True},
        {"scenario": "approve", "passed": False, "create_ms": 99999,
         "workflow_ms": 99999, "source_unchanged": False, "sse_replay_verified": False},
    ])
    assert result["latency_sample_count"] == 1
    assert result["workflow_latency_ms"]["p95"] == 10
    assert result["create_latency_ms"]["mean"] == 4


@pytest.mark.parametrize("raw", [
    'id: abc\nevent: task_created\ndata: {}\n\n',
    'id: 1\nevent: task_created\ndata: {invalid}\n\n',
    'id: 1\nevent: task_created\ndata: {}',
])
def test_malformed_sse_rejected(raw):
    with pytest.raises((ValueError, RuntimeError)):
        parse_sse(raw)


def test_hanging_event_stream_is_cancelled(monkeypatch):
    app = FastAPI()
    closed = threading.Event()

    @app.get("/api/v1/tasks/{task_id}/events")
    async def events(task_id: str):
        async def stream():
            try:
                while True:
                    yield b": heartbeat\n\n"
                    await asyncio.sleep(0.01)
            finally:
                closed.set()
        return StreamingResponse(stream(), media_type="text/event-stream")

    monkeypatch.setattr(evaluation, "SSE_TIMEOUT_SECONDS", 0.1)
    with TestClient(app) as client:
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            evaluation.read_events(client, "synthetic-task")
        assert time.monotonic() - started < 2
        assert closed.wait(1)


def test_event_replay_mismatch_rejected(monkeypatch):
    task_id = "00000000-0000-4000-8000-000000000001"
    sequence = [
        ("task_created", "pending", {}),
        ("task_started", "running", {}),
        ("approval_requested", "waiting_approval", {"operation": "apply_patch", "approval_state": "pending"}),
        ("approval_resolved", "waiting_approval", {"operation": "apply_patch", "approval_state": "denied"}),
        ("task_resumed", "running", {}),
        ("task_failed", "failed", {}),
    ]
    events = [
        {"id": i, "event": name, "data": {
            "task_id": task_id, "sequence": i, "event_type": name,
            "timestamp": "2026-01-01T00:00:00Z", "status": status,
            "metadata": metadata}}
        for i, (name, status, metadata) in enumerate(sequence, 1)
    ]
    def replay(_client, _task_id, last_event_id=None):
        return events

    monkeypatch.setattr(evaluation, "read_events", replay)
    with pytest.raises(RuntimeError, match="replay"):
        evaluation.verify_events(None, task_id, "failed")


def test_out_of_order_lifecycle_rejected(monkeypatch):
    task_id = "00000000-0000-4000-8000-000000000001"
    sequence = [
        ("task_created", "pending", {}),
        ("task_started", "running", {}),
        ("approval_requested", "waiting_approval", {"operation": "apply_patch", "approval_state": "pending"}),
        ("task_resumed", "running", {}),
        ("approval_resolved", "waiting_approval", {"operation": "apply_patch", "approval_state": "denied"}),
        ("task_failed", "failed", {}),
    ]
    events = [
        {"id": index, "event": kind, "data": {
            "task_id": task_id, "sequence": index, "event_type": kind,
            "timestamp": "2026-01-01T00:00:00Z", "status": status,
            "metadata": metadata}}
        for index, (kind, status, metadata) in enumerate(sequence, 1)
    ]
    monkeypatch.setattr(evaluation, "read_events", lambda *_args, **_kwargs: events)
    with pytest.raises(RuntimeError, match="lifecycle event sequence"):
        evaluation.verify_events(None, task_id, "failed")


def test_unexpected_http_response_fails():
    app = FastAPI()
    with TestClient(app) as client:
        with pytest.raises(Exception) as error:
            evaluation.get_task(client, "does-not-exist")
    assert type(error.value).__name__ == "HTTPStatusError"


def test_trial_cleans_temporary_workspace_on_factory_error(dist, monkeypatch):
    original = evaluation.tempfile.TemporaryDirectory
    directories = []

    def temp_directory(*args, **kwargs):
        temp = original(*args, **kwargs)
        directories.append(temp.name)
        return temp

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic factory failure")

    monkeypatch.setattr(evaluation.tempfile, "TemporaryDirectory", temp_directory)
    monkeypatch.setattr(evaluation, "create_app", fail)
    with pytest.raises(RuntimeError, match="synthetic factory failure"):
        evaluate_trial(dist, "approve")
    assert len(directories) == 1
    assert not evaluation.Path(directories[0]).exists()


def test_trials_use_separate_apps_and_clean_workspaces(dist, monkeypatch):
    original = evaluation.create_app
    apps = []
    workspaces = []

    def capture(workspace, *args, **kwargs):
        app = original(workspace, *args, **kwargs)
        apps.append(app)
        workspaces.append(workspace)
        return app

    monkeypatch.setattr(evaluation, "create_app", capture)
    assert evaluate_trial(dist, "deny")["passed"] is True
    assert evaluate_trial(dist, "cancel")["passed"] is True
    assert apps[0] is not apps[1]
    assert workspaces[0] != workspaces[1]
    assert all(not workspace.exists() for workspace in workspaces)


def test_main_preserves_failed_records_and_reports_nonzero(dist, tmp_path, monkeypatch):
    def trial(_dist, scenario):
        if scenario == "deny":
            raise RuntimeError("private diagnostic should not appear")
        return {
            "scenario": scenario, "passed": True, "status": "completed",
            "create_ms": 1, "workflow_ms": 2, "approval_count": 2,
            "event_count": 3, "source_unchanged": True,
            "sse_replay_verified": True, "diagnostic": "",
        }

    monkeypatch.setattr(evaluation, "evaluate_trial", trial)
    output = tmp_path / "results"
    assert evaluation.main(["--trials", "1", "--web-dist", str(dist),
                            "--output-dir", str(output)]) == 1
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    with (output / "results.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    failure = next(row for row in rows if row["scenario"] == "deny")
    assert failure["passed"] == "False"
    assert failure["diagnostic"] == "RuntimeError"
    assert "private diagnostic" not in (output / "results.csv").read_text(encoding="utf-8")
    assert summary["failed_runs"] == 1
    assert summary["latency_sample_count"] == 2
