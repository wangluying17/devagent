"""Interactive end-to-end smoke test for the service runtime."""

import argparse
import secrets
import time

from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from devagent.coding.benchmark import BENCHMARK_TASKS

from devagent.orchestration.benchmark import (
    ReferenceMultiRoleProvider,
)

from devagent.service.api import create_runtime_app


TERMINAL_STATES = {
    "completed",
    "failed",
    "cancelled",
    "interrupted",
}


def wait_for_update(client, task_id):

    deadline = time.monotonic() + 180

    while time.monotonic() < deadline:

        response = client.get(
            f"/api/v1/tasks/{task_id}"
        )
        response.raise_for_status()

        task = response.json()

        if task["status"] in TERMINAL_STATES:
            return task, None

        response = client.get(
            f"/api/v1/tasks/{task_id}/approvals"
        )
        response.raise_for_status()

        for approval in response.json():

            if approval["state"] == "pending":
                return task, approval

        time.sleep(0.2)

    raise RuntimeError(
        "runtime update timed out"
    )


def run_smoke(live):

    task = next(
        item
        for item in BENCHMARK_TASKS
        if item.task_id == "addition"
    )

    if live:

        print(
            "Live mode uses the configured model API "
            "and may incur charges."
        )

        answer = input(
            "Start live evaluation? [y/N]: "
        )

        if answer.strip().lower() != "y":
            return 1

    with TemporaryDirectory(
        prefix="devagent-service-runtime-"
    ) as directory:

        workspace = Path(directory)

        source = workspace / "solution.py"

        source.write_text(
            task.buggy_source,
            encoding="utf-8",
        )

        tests = workspace / "test_solution.py"

        tests.write_text(
            task.public_tests,
            encoding="utf-8",
        )

        original_tests = tests.read_bytes()

        token = secrets.token_urlsafe(32)

        provider_factory = (
            None
            if live
            else lambda: ReferenceMultiRoleProvider(task)
        )

        app = create_runtime_app(
            workspace_root=workspace,
            enabled=True,
            service_token=token,
            provider_factory=provider_factory,
        )

        headers = {
            "Authorization": f"Bearer {token}"
        }

        with TestClient(
            app,
            base_url="http://localhost",
            headers=headers,
        ) as client:

            response = client.post(
                "/api/v1/tasks",
                json={
                    "task": task.description,
                    "workspace": ".",
                    "editable_files": ["solution.py"],
                    "strategy": "multi",
                    "max_attempts": 1,
                    "max_model_calls": 4,
                    "allow_model_data": True,
                },
            )

            response.raise_for_status()

            task_id = response.json()["task_id"]

            print("Created task:", task_id)

            print(
                "Model backend:",
                "live" if live else "reference",
            )

            while True:

                result, approval = wait_for_update(
                    client,
                    task_id,
                )

                if approval is None:
                    break

                print("\n=== Approval Required ===")

                print(
                    "Operation:",
                    approval["operation"],
                )

                print(
                    "Digest:",
                    approval["operation_digest"],
                )

                print(
                    "Preview:",
                    approval["preview"],
                )

                print(
                    "Expires:",
                    approval["expires_at"],
                )

                answer = input(
                    "Approve this operation? [y/N]: "
                )

                decision = (
                    "approve"
                    if answer.strip().lower() == "y"
                    else "deny"
                )

                response = client.post(
                    f"/api/v1/tasks/{task_id}/approvals/"
                    f"{approval['approval_id']}",
                    json={
                        "decision": decision,
                        "operation_digest": (
                            approval["operation_digest"]
                        ),
                    },
                )

                response.raise_for_status()

                print(
                    "Approval decision accepted:",
                    decision,
                )

            print(
                "\nFinal task status:",
                result["status"],
            )

            summary = result.get("runtime_summary")

            if summary is None:

                print("Runtime summary unavailable")
                return 1

            print(
                "Repair status:",
                summary["repair_status"],
            )

            print(
                "Repair verified:",
                summary["repair_verified"],
            )

            print(
                "API usage:",
                summary.get("api_usage"),
            )

            if (
                result["status"] != "completed"
                or not summary["repair_verified"]
            ):
                return 1

            repaired = source.read_text(
                encoding="utf-8"
            )

            assert repaired != task.buggy_source

            if not live:
                assert repaired == task.reference_source

            assert tests.read_bytes() == original_tests

            print("\nRepaired source:")
            print(repaired)

            print("Original tests unchanged: True")
            print("PASS: real runtime service repair")

    return 0


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--live",
        action="store_true",
        help="use the configured model API",
    )

    args = parser.parse_args()

    return run_smoke(args.live)


if __name__ == "__main__":
    raise SystemExit(main())
