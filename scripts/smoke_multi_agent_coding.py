
"""Smoke test for approval-gated multi-agent coding."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from devagent.coding.approval import ApprovalGate

from devagent.coding.approved_actions import (
    ApprovedCodingActions,
)

from devagent.coding.models import CodingMode

from devagent.coding import repair_cli

from devagent.orchestration import (
    run_multi_agent_repair,
)


SOURCE = (
    "def add(a, b):\n"
    "    return a - b\n"
)

REPAIRED = (
    "def add(a, b):\n"
    "    return a + b\n"
)

TEST_SOURCE = (
    "from calculator import add\n"
    "\n"
    "\n"
    "def test_add_positive():\n"
    "    assert add(2, 3) == 5\n"
    "\n"
    "\n"
    "def test_add_zero():\n"
    "    assert add(7, 0) == 7\n"
)


class FakeProvider:

    def __init__(self):

        self.last_usage = None

        self.responses = iter(
            [
                "replace subtraction with addition",
                json.dumps(
                    {
                        "path": "calculator.py",
                        "source": REPAIRED,
                    }
                ),
                json.dumps(
                    {
                        "decision": "accept",
                        "feedback": (
                            "minimal operator correction"
                        ),
                    }
                ),
                json.dumps(
                    {
                        "repair_verified": True,
                        "summary": (
                            "baseline failure repaired"
                        ),
                    }
                ),
            ]
        )

    def complete(
        self,
        messages,
        tools=None,
        tool_choice=None,
    ):

        assert tools is None
        assert tool_choice is None

        return {
            "role": "assistant",
            "content": next(self.responses),
        }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--live",
        action="store_true",
        help="use the configured real model provider",
    )

    args = parser.parse_args()

    # reuse the existing terminal approval implementation
    reviewer = getattr(
        repair_cli,
        "human_reviewer",
        None,
    )

    if not callable(reviewer):

        raise RuntimeError(
            "existing human reviewer is unavailable"
        )

    if args.live:

        print(
            "Live mode will send synthetic source code "
            "and test evidence to the configured model."
        )

        print(
            "Maximum four model calls in this smoke test."
        )

        if input(
            "Start live evaluation? [y/N]: "
        ).strip().lower() != "y":

            print("Cancelled")

            return 1

        from devagent.cli import (
            DeepSeekProvider,
            load_settings,
        )

        provider = DeepSeekProvider(
            load_settings()
        )

    else:

        provider = FakeProvider()

    with TemporaryDirectory(
        prefix="devagent-multi-agent-",
    ) as directory:

        workspace = Path(directory)

        (
            workspace / "calculator.py"
        ).write_text(
            SOURCE,
            encoding="utf-8",
        )

        (
            workspace / "test_calculator.py"
        ).write_text(
            TEST_SOURCE,
            encoding="utf-8",
        )

        gate = ApprovalGate(
            workspace,
            CodingMode.REPAIR,
            uuid4(),
        )

        actions = ApprovedCodingActions(
            gate
        )

        print(
            "\n=== Multi-Agent Coding Repair ==="
        )

        print(
            "Workspace:",
            workspace,
        )

        result = run_multi_agent_repair(
            actions=actions,
            provider=provider,
            human_reviewer=reviewer,
            task=(
                "Fix calculator.add so it "
                "returns the sum of its arguments."
            ),
            editable_files=(
                "calculator.py",
            ),
            max_attempts=1,
        )

        print(
            "\n=== Repair Verification ==="
        )

        print(
            "Repair status:",
            result.repair.status.value,
        )

        print(
            "Verified:",
            result.repair.repair_verified,
        )

        print(
            "Tester status:",
            result.tester_status,
        )

        print(
            "Applied patches:",
            result.repair.applied_patches,
        )

        print(
            "\n=== Proposal Workflows ==="
        )

        for attempt in result.proposal_attempts:

            print(
                "Attempt:",
                attempt.attempt,
            )

            print(
                "Roles:",
                attempt.dispatch_order,
            )

            print(
                "Artifacts:",
                attempt.artifact_count,
            )

            print(
                "Messages:",
                attempt.message_count,
            )

        print(
            "\n=== Role Usage ==="
        )

        print(
            json.dumps(
                result.usage,
                indent=2,
            )
        )

        if not result.repair.repair_verified:

            print(
                "FAIL: repair was not verified"
            )

            return 1

        actual = (
            workspace / "calculator.py"
        ).read_text(
            encoding="utf-8"
        )

        if not args.live:

            assert actual == REPAIRED

            assert result.usage["total"][
                "attempted_calls"
            ] == 4

        print(
            "\nPASS: multi-agent coding repair"
        )

        if result.tester_status != "completed":

            print(
                "Warning: advisory tester analysis "
                "was unavailable."
            )

            return 1

    return 0


if __name__ == "__main__":

    raise SystemExit(
        main()
    )
