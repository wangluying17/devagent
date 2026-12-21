"""Interactive smoke test for simulated service approvals."""

import os
import time

from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from devagent.service.api import create_approval_demo_app


def wait_for_approval(client, task_id):

    deadline = time.monotonic() + 5

    while time.monotonic() < deadline:

        response = client.get(
            f"/api/v1/tasks/{task_id}/approvals"
        )
        response.raise_for_status()

        for approval in response.json():

            if approval["state"] == "pending":
                return approval

        time.sleep(0.1)

    raise RuntimeError("pending approval not found")


def main():

    with TemporaryDirectory(
        prefix="devagent-approval-demo-"
    ) as directory:

        workspace = Path(directory)
        source = workspace / "calculator.py"

        original = (
            "def add(a, b):\n"
            "    return a - b\n"
        )

        source.write_text(
            original,
            encoding="utf-8",
        )

        os.environ["DEVAGENT_WORKSPACE_ROOT"] = (
            str(workspace)
        )

        app = create_approval_demo_app()

        with TestClient(
            app,
            base_url="http://localhost",
        ) as client:

            response = client.post(
                "/api/v1/tasks",
                json={
                    "task": "Fix the addition bug",
                    "workspace": ".",
                    "editable_files": ["calculator.py"],
                    "strategy": "multi",
                    "max_attempts": 1,
                },
            )

            response.raise_for_status()
            task_id = response.json()["task_id"]

            print("Created task:", task_id)

            for operation in (
                "apply_patch",
                "run_tests",
            ):

                approval = wait_for_approval(
                    client,
                    task_id,
                )

                assert (
                    approval["operation"] == operation
                )

                print("\n=== Approval Required ===")
                print("Operation:", operation)
                print("Preview:", approval["preview"])
                print("Expires:", approval["expires_at"])

                answer = input(
                    "Approve simulated operation? [y/N]: "
                )

                if answer.strip().lower() != "y":

                    print("Approval declined")
                    return 1

                response = client.post(
                    f"/api/v1/tasks/{task_id}/approvals/"
                    f"{approval['approval_id']}",
                    json={
                        "decision": "approve",
                        "operation_digest": (
                            approval["operation_digest"]
                        ),
                    },
                )

                response.raise_for_status()

                print("Approval accepted")

            deadline = time.monotonic() + 5

            while time.monotonic() < deadline:

                response = client.get(
                    f"/api/v1/tasks/{task_id}"
                )
                response.raise_for_status()

                result = response.json()

                if result["status"] == "completed":
                    break

                time.sleep(0.1)

            else:
                raise RuntimeError(
                    "task did not complete"
                )

            assert source.read_text(
                encoding="utf-8"
            ) == original

            print("\nFinal status: completed")
            print("Source unchanged: True")
            print("PASS: simulated approval workflow")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())