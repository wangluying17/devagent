
"""Evaluate simulated service workflows through the ASGI interface."""

import argparse
import asyncio
import csv
import hashlib
import json
import math
import statistics
import tempfile
import time
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from devagent.service.api import create_app
from devagent.service.deployment import attach_dashboard
from devagent.service.executor import SimulatedApprovalExecutor
from devagent.service.models import TaskEvent


SCENARIOS = ("approve", "deny", "cancel")

TERMINAL_STATES = {
    "completed",
    "failed",
    "cancelled",
    "interrupted",
}

EXPECTED_PREVIEWS = {
    "apply_patch": (
        "Synthetic patch preview: no files will be modified."
    ),
    "run_tests": (
        "Synthetic test preview: no tests or commands will be run."
    ),
}

SOURCE = "def add(a, b):\n    return a - b\n"

TASK_URL = "/api/v1/tasks"

POLL_SECONDS = 0.05
WAIT_SECONDS = 30
SSE_TIMEOUT_SECONDS = 5
REQUEST_TIMEOUT_SECONDS = 5


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def milliseconds(start):
    return round(
        (time.perf_counter() - start) * 1000,
        3,
    )


def get_json(response):
    response.raise_for_status()
    return response.json()


def bounded_request(client, method, path, *, timeout=REQUEST_TIMEOUT_SECONDS, **kwargs):
    async def request():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=client.app),
            base_url=str(client.base_url),
        ) as session:
            return await asyncio.wait_for(
                session.request(method, path, **kwargs), timeout=timeout
            )

    return client.portal.call(request)


def get_task(client, task_id):
    return get_json(
        bounded_request(client, "GET", f"{TASK_URL}/{task_id}")
    )


def get_approvals(client, task_id):
    return get_json(
        bounded_request(client, "GET",
            f"{TASK_URL}/{task_id}/approvals"
        )
    )


def wait_for_approval(client, task_id, seen):
    deadline = time.monotonic() + WAIT_SECONDS

    while time.monotonic() < deadline:
        approvals = get_approvals(client, task_id)

        pending = [
            item for item in approvals
            if item["state"] == "pending"
            and item["approval_id"] not in seen
        ]

        require(
            len(pending) <= 1,
            "multiple pending approvals",
        )

        if pending:
            return pending[0]

        task = get_task(client, task_id)

        require(
            task["status"] not in TERMINAL_STATES,
            "task ended before expected approval",
        )

        time.sleep(POLL_SECONDS)

    raise TimeoutError("approval wait timed out")


def wait_for_terminal(client, task_id):
    deadline = time.monotonic() + WAIT_SECONDS

    while time.monotonic() < deadline:
        task = get_task(client, task_id)

        if task["status"] in TERMINAL_STATES:
            return task

        time.sleep(POLL_SECONDS)

    raise TimeoutError("terminal state wait timed out")


def check_simulated_approval(approval, operation):
    require(
        approval["operation"] == operation,
        "unexpected approval operation",
    )

    require(
        approval["state"] == "pending",
        "approval is not pending",
    )

    require(
        approval["preview"] == EXPECTED_PREVIEWS[operation],
        "approval is not the expected synthetic operation",
    )
    require(bool(approval.get("operation_digest")), "missing operation digest")
    require(bool(approval.get("expires_at")), "missing approval expiry")


def decide(client, task_id, approval, decision):
    approval_id = approval["approval_id"]

    response = bounded_request(client, "POST",
        f"{TASK_URL}/{task_id}/approvals/{approval_id}",
        json={
            "decision": decision,
            "operation_digest": approval["operation_digest"],
        },
    )

    response.raise_for_status()


def parse_sse(text):
    events = []
    current = {}
    data = []

    for line in text.splitlines():
        if not line:
            if data:
                require("id" in current and "event" in current, "invalid SSE frame")
                try:
                    current["data"] = json.loads("\n".join(data))
                except json.JSONDecodeError as error:
                    raise RuntimeError("invalid SSE data") from error

                events.append(current)

            current = {}
            data = []
            continue

        if line.startswith(":"):
            continue

        field, separator, value = line.partition(":")

        if not separator:
            continue

        if value.startswith(" "):
            value = value[1:]

        if field == "data":
            data.append(value)

        elif field == "id":
            require("id" not in current and value.isascii() and value.isdecimal(), "invalid SSE id")
            current["id"] = int(value)

        elif field == "event":
            require("event" not in current and bool(value), "invalid SSE event")
            current["event"] = value

    require(
        not data and not current,
        "incomplete SSE frame",
    )

    return events


def read_events(client, task_id, last_event_id=None):
    headers = {
        "Accept": "text/event-stream",
    }

    if last_event_id is not None:
        headers["Last-Event-ID"] = str(last_event_id)

    response = bounded_request(client, "GET",
        f"{TASK_URL}/{task_id}/events",
        headers=headers,
        timeout=SSE_TIMEOUT_SECONDS,
    )

    response.raise_for_status()

    require(
        response.headers.get(
            "content-type",
            "",
        ).startswith("text/event-stream"),
        "invalid SSE content type",
    )

    return parse_sse(response.text)


def verify_events(client, task_id, status):
    events = read_events(client, task_id)

    require(
        bool(events),
        "empty event history",
    )

    ids = [
        event["id"]
        for event in events
    ]

    require(
        ids == list(range(1, len(ids) + 1)),
        "invalid event sequence",
    )

    for event in events:
        require("id" in event and "event" in event, "missing SSE event fields")
        payload = TaskEvent.model_validate(event["data"])
        require(
            event["data"]["task_id"] == task_id,
            "event belongs to another task",
        )
        require(event["id"] == payload.sequence, "SSE sequence mismatch")
        require(event["event"] == payload.event_type.value, "SSE event type mismatch")

    expected_types = ["task_created", "task_started", "approval_requested", "approval_resolved"]
    if status == "completed":
        expected_types += [
            "approval_consumed", "task_resumed", "approval_requested",
            "approval_resolved", "approval_consumed", "task_resumed", "task_completed",
        ]
    elif status == "failed":
        expected_types += ["task_resumed", "task_failed"]
    elif status == "cancelled":
        expected_types += ["task_cancellation_requested", "task_cancelled"]
    else:
        raise RuntimeError("unexpected terminal status")
    require([event["event"] for event in events] == expected_types, "lifecycle event sequence mismatch")
    approval_events = [
        (event["event"], event["data"]["metadata"].get("operation"),
         event["data"]["metadata"].get("approval_state"))
        for event in events if event["event"].startswith("approval_")
    ]
    expected = [("approval_requested", "apply_patch", "pending")]
    if status == "completed":
        expected += [
            ("approval_resolved", "apply_patch", "approved"),
            ("approval_consumed", "apply_patch", "consumed"),
            ("approval_requested", "run_tests", "pending"),
            ("approval_resolved", "run_tests", "approved"),
            ("approval_consumed", "run_tests", "consumed"),
        ]
    elif status == "failed":
        expected.append(("approval_resolved", "apply_patch", "denied"))
    elif status == "cancelled":
        expected.append(("approval_resolved", "apply_patch", "cancelled"))
    require(approval_events == expected, "approval event sequence mismatch")

    require(
        events[-1]["data"]["status"] == status,
        "terminal event mismatch",
    )

    replay = read_events(
        client,
        task_id,
        last_event_id=ids[0],
    )

    require(
        replay == events[1:],
        "SSE replay mismatch",
    )
    require(not read_events(client, task_id, last_event_id=ids[-1]), "terminal replay was not empty")

    return len(events)


def evaluate_trial(dist, scenario):
    require(
        scenario in SCENARIOS,
        "unknown scenario",
    )

    with tempfile.TemporaryDirectory(
        prefix="devagent-service-eval-"
    ) as directory:
        workspace = Path(directory)

        source = workspace / "calculator.py"

        source.write_text(
            SOURCE,
            encoding="utf-8",
        )

        before = digest(source)

        app = attach_dashboard(
            create_app(workspace, executor=SimulatedApprovalExecutor()), dist
        )

        with TestClient(
            app,
            base_url="http://127.0.0.1:8000",
        ) as client:
            health = get_json(
                bounded_request(client, "GET", "/health")
            )

            require(
                health.get("execution_mode")
                == "simulated",
                "evaluation requires simulated mode",
            )

            bounded_request(client, "GET", "/").raise_for_status()

            start = time.perf_counter()

            task = get_json(
                bounded_request(client, "POST",
                    TASK_URL,
                    json={
                        "task": "Fix calculator addition.",
                        "workspace": ".",
                        "editable_files": [
                            "calculator.py"
                        ],
                        "strategy": "single",
                        "max_attempts": 1,
                    },
                )
            )

            create_ms = milliseconds(start)

            task_id = task["task_id"]
            seen = set()

            approval = wait_for_approval(
                client,
                task_id,
                seen,
            )

            check_simulated_approval(
                approval,
                "apply_patch",
            )

            seen.add(approval["approval_id"])

            if scenario == "approve":
                decide(
                    client,
                    task_id,
                    approval,
                    "approve",
                )

                approval = wait_for_approval(
                    client,
                    task_id,
                    seen,
                )

                check_simulated_approval(
                    approval,
                    "run_tests",
                )

                seen.add(
                    approval["approval_id"]
                )

                decide(
                    client,
                    task_id,
                    approval,
                    "approve",
                )

            elif scenario == "deny":
                decide(
                    client,
                    task_id,
                    approval,
                    "deny",
                )

            else:
                bounded_request(client, "POST",
                    f"{TASK_URL}/{task_id}/cancel"
                ).raise_for_status()

            final = wait_for_terminal(
                client,
                task_id,
            )

            workflow_ms = milliseconds(start)
            status = final["status"]

            approvals = get_approvals(
                client,
                task_id,
            )

            if scenario == "approve":
                require(
                    status == "completed",
                    "approved workflow did not complete",
                )

                require(
                    len(approvals) == 2,
                    "unexpected approval count",
                )

                require(
                    all(
                        item["state"] == "consumed"
                        for item in approvals
                    ),
                    "approved operations not consumed",
                )

            elif scenario == "deny":
                require(
                    status == "failed",
                    "denied workflow did not fail",
                )

                require(
                    len(approvals) == 1
                    and approvals[0]["state"] == "denied",
                    "denied operation continued",
                )

            else:
                require(
                    status == "cancelled",
                    "cancelled workflow did not stop",
                )

                require(len(approvals) == 1 and approvals[0]["state"] == "cancelled",
                        "cancelled task retained authorization")

            if scenario in {"deny", "cancel"}:
                stale = bounded_request(
                    client, "POST",
                    f"{TASK_URL}/{task_id}/approvals/{approval['approval_id']}",
                    json={"decision": "approve", "operation_digest": approval["operation_digest"]},
                )
                require(stale.status_code == 409, "resolved approval remained usable")

            event_count = verify_events(
                client,
                task_id,
                status,
            )

            unchanged = digest(source) == before

            require(
                unchanged,
                "simulated workflow modified source",
            )

            return {
                "scenario": scenario,
                "passed": True,
                "status": status,
                "create_ms": create_ms,
                "workflow_ms": workflow_ms,
                "approval_count": len(approvals),
                "event_count": event_count,
                "source_unchanged": unchanged,
                "sse_replay_verified": True,
                "diagnostic": "",
            }


def latency_summary(values):
    if not values:
        return {
            "mean": None,
            "p50": None,
            "p95": None,
        }

    ordered = sorted(values)

    index = max(
        0,
        math.ceil(len(ordered) * 0.95) - 1,
    )

    return {
        "mean": round(statistics.mean(values), 3),
        "p50": round(statistics.median(values), 3),
        "p95": ordered[index],
    }


def summarize(records):
    passed = [
        record for record in records
        if record["passed"]
    ]

    return {
        "mode": "simulated_asgi",
        "total_runs": len(records),
        "passed_runs": len(passed),
        "failed_runs": len(records) - len(passed),
        "workflow_success_rate": (
            len(passed) / len(records)
            if records else None
        ),
        "latency_sample_count": len(passed),
        "create_latency_ms": latency_summary([
            record["create_ms"]
            for record in passed
        ]),
        "workflow_latency_ms": latency_summary([
            record["workflow_ms"]
            for record in passed
        ]),
        "source_unchanged_runs": sum(
            record["source_unchanged"]
            for record in passed
        ),
        "sse_replay_verified_runs": sum(
            record["sse_replay_verified"]
            for record in passed
        ),
        "scenario_results": {
            scenario: {
                "total": sum(
                    record["scenario"] == scenario
                    for record in records
                ),
                "passed": sum(
                    record["scenario"] == scenario
                    for record in passed
                ),
                "workflow_latency_ms": latency_summary([
                    record["workflow_ms"]
                    for record in passed
                    if record["scenario"] == scenario
                ]),
            }
            for scenario in SCENARIOS
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate simulated service workflows",
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--web-dist",
        type=Path,
        default=Path("web/dist"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args(argv)

    if not 1 <= args.trials <= 50:
        parser.error("trials must be between 1 and 50")

    dist = args.web_dist.resolve()

    if not (dist / "index.html").is_file():
        parser.error("dashboard build not found")

    args.output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    records = []

    for trial in range(1, args.trials + 1):
        for scenario in SCENARIOS:
            print(
                f"=== {scenario} / trial {trial} ===",
                flush=True,
            )

            try:
                record = evaluate_trial(
                    dist,
                    scenario,
                )

            except Exception as error:
                record = {
                    "scenario": scenario,
                    "passed": False,
                    "status": "evaluation_failed",
                    "create_ms": None,
                    "workflow_ms": None,
                    "approval_count": None,
                    "event_count": None,
                    "source_unchanged": None,
                    "sse_replay_verified": None,
                    "diagnostic": type(error).__name__,
                }

            record["trial"] = trial

            records.append(record)

            print(
                json.dumps(record, indent=2),
                flush=True,
            )

    summary = summarize(records)

    summary["trials_per_scenario"] = args.trials

    with (
        args.output_dir / "results.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(records[0]),
        )

        writer.writeheader()
        writer.writerows(records)

    (
        args.output_dir / "summary.json"
    ).write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n=== Service Evaluation Summary ===")
    print(json.dumps(summary, indent=2))

    print(f"\nResults: {args.output_dir}")

    return 0 if summary["failed_runs"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
