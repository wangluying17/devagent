"""Demonstrate task event replay and reconnection without a real model."""

import json
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep

from fastapi.testclient import TestClient

from devagent.service.api import create_app
from devagent.service.executor import SimulatedTaskExecutor


def bounded_request(client, method, path, **kwargs):
    result = Queue(maxsize=1)

    def send():
        try:
            result.put((client.request(method, path, **kwargs), None))
        except Exception as error:
            result.put((None, error))

    worker = Thread(target=send, daemon=True)
    worker.start()
    worker.join(timeout=5)
    if worker.is_alive():
        raise TimeoutError("service request did not finish")
    response, error = result.get_nowait()
    if error is not None:
        raise error
    return response


def parse_events(text: str) -> list[dict]:
    events = []
    for frame in text.split("\n\n"):
        if not frame or frame.startswith(":"):
            continue
        fields = dict(line.split(": ", 1) for line in frame.splitlines())
        data = json.loads(fields["data"])
        if int(fields["id"]) != data["sequence"] or fields["event"] != data["event_type"]:
            raise RuntimeError("invalid SSE event frame")
        events.append(data)
    return events


def main():
    with TemporaryDirectory(prefix="devagent-service-events-") as directory:
        workspace = Path(directory)
        source = workspace / "calculator.py"
        source.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        before = source.read_bytes()
        app = create_app(workspace, executor=SimulatedTaskExecutor(duration=0.05))

        with TestClient(app, base_url="http://localhost") as client:
            response = bounded_request(
                client, "POST",
                "/api/v1/tasks",
                json={"task": "Simulate a repair", "editable_files": ["calculator.py"]},
            )
            response.raise_for_status()
            task_id = response.json()["task_id"]
            endpoint = f"/api/v1/tasks/{task_id}"
            deadline = monotonic() + 5
            while monotonic() < deadline:
                status = bounded_request(client, "GET", endpoint).json()["status"]
                if status == "completed":
                    break
                if status in {"failed", "cancelled", "interrupted"}:
                    raise RuntimeError(f"simulation ended with {status}")
                sleep(0.01)
            else:
                raise TimeoutError("simulation did not finish")

            history = bounded_request(client, "GET", f"{endpoint}/events")
            history.raise_for_status()
            if not history.headers["content-type"].startswith("text/event-stream"):
                raise RuntimeError("unexpected event content type")
            events = parse_events(history.text)
            if [event["event_type"] for event in events] != [
                "task_created", "task_started", "task_completed"
            ]:
                raise RuntimeError("unexpected task lifecycle")
            print("Complete history:", [(item["sequence"], item["status"]) for item in events])

            reconnect = bounded_request(
                client, "GET",
                f"{endpoint}/events",
                headers={"Last-Event-ID": str(events[0]["sequence"])},
            )
            reconnect.raise_for_status()
            remaining = parse_events(reconnect.text)
            if remaining != events[1:]:
                raise RuntimeError("replay duplicated or missed an event")
            print("Reconnected history:", [(item["sequence"], item["status"]) for item in remaining])
            if source.read_bytes() != before:
                raise RuntimeError("simulation modified source")

        print("Terminal streams closed; temporary workspace removed on exit.")


if __name__ == "__main__":
    main()
