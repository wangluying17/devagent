"""Demonstrate bounded simulated service execution in a temporary workspace."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from fastapi.testclient import TestClient

from devagent.service.api import create_app
from devagent.service.executor import SimulatedTaskExecutor


def wait_for(client, task_ids, statuses, timeout=10):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        results = [client.get(f"/api/v1/tasks/{task_id}").json() for task_id in task_ids]
        if all(item["status"] in statuses for item in results):
            return results
        sleep(0.01)
    raise TimeoutError("timed out waiting for simulated tasks")


def main():
    with TemporaryDirectory(prefix="devagent-service-") as directory:
        workspace = Path(directory)
        source = workspace / "calculator.py"
        source.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        original = source.read_bytes()
        app = create_app(
            workspace,
            executor=SimulatedTaskExecutor(duration=1.0),
            max_concurrency=2,
            queue_capacity=4,
        )
        payload = {"task": "Simulate a repair task", "editable_files": ["calculator.py"]}

        with TestClient(app, base_url="http://localhost") as client:
            print("Health:", client.get("/health").json())
            print("Maximum concurrency:", app.state.task_manager.max_concurrency)
            task_ids = []
            for _ in range(2):
                response = client.post("/api/v1/tasks", json=payload)
                response.raise_for_status()
                task_ids.append(response.json()["task_id"])
            print("Initial statuses:", [
                client.get(f"/api/v1/tasks/{task_id}").json()["status"]
                for task_id in task_ids
            ])
            finished = wait_for(client, task_ids, {"completed"})
            print("Completed simulated tasks:", [item["status"] for item in finished])

            response = client.post("/api/v1/tasks", json=payload)
            response.raise_for_status()
            cancelled_id = response.json()["task_id"]
            cancelled = client.post(f"/api/v1/tasks/{cancelled_id}/cancel")
            cancelled.raise_for_status()
            final = wait_for(client, [cancelled_id], {"cancelled"})[0]
            print("Cancelled simulated task:", final["status"])
            if source.read_bytes() != original:
                raise RuntimeError("simulated execution modified source")

        print("Service stopped; temporary workspace removed on exit.")


if __name__ == "__main__":
    main()
