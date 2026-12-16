from argparse import ArgumentParser
from difflib import unified_diff
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import shutil
import subprocess

from devagent.coding.approval import (
    ApprovalGate,
)
from devagent.coding.approved_actions import (
    ApprovedCodingActions,
    PatchApproval,
    TestApproval,
)
from devagent.coding.models import CodingMode
from devagent.coding.proposer import (
    ModelPatchProposer,
)
from devagent.coding.repair import (
    RepairLoop,
)


ORIGINAL = (
    "def add(a, b):\n"
    "    return a - b\n"
)

INTERMEDIATE = (
    "def add(a, b):\n"
    "    return a if b == 0 else a + b + 1\n"
)

REPAIRED = (
    "def add(a, b):\n"
    "    return a + b\n"
)

TEST_SOURCE = (
    "from calculator import add\n"
    "\n"
    "def test_add():\n"
    "    assert add(2, 3) == 5\n"
    "\n"
    "def test_zero():\n"
    "    assert add(4, 0) == 4\n"
    "\n"
    "def test_negative():\n"
    "    assert add(-2, -3) == -5\n"
)


class ScriptedProposer:

    def propose(
        self,
        request,
    ):

        print(
            f"\n=== Model Attempt "
            f"{request.attempt}/"
            f"{request.max_attempts} ==="
        )

        print("Test feedback:")

        print(request.feedback)

        source = dict(
            request.sources
        )["calculator.py"]

        replacement = (
            INTERMEDIATE
            if request.attempt == 1
            else REPAIRED
        )

        return "".join(
            unified_diff(
                source.splitlines(
                    keepends=True
                ),
                replacement.splitlines(
                    keepends=True
                ),
                fromfile="a/calculator.py",
                tofile="b/calculator.py",
            )
        )


class CliProvider:
    """Live smoke adapter for the existing DevAgent CLI."""

    def __init__(
        self,
        workspace,
    ):

        self.workspace = workspace

        self.executable = shutil.which(
            "devagent"
        )

        if self.executable is None:
            raise RuntimeError(
                "devagent command unavailable"
            )

    def complete(
        self,
        messages,
        *,
        tools,
        tool_choice,
    ):

        if (
            tools is not None
            or tool_choice is not None
        ):
            raise RuntimeError(
                "tools are not permitted"
            )

        prompt = "\n\n".join(
            message["content"]
            for message in messages
        )

        result = subprocess.run(
            [
                self.executable,
                prompt,
                "--workspace",
                str(self.workspace),
                "--max-steps",
                "1",
                "--token-budget",
                "12000",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

        if result.returncode != 0:

            raise RuntimeError(
                "live proposal command failed"
            )

        return {
            "role": "assistant",
            "content": result.stdout,
        }


def reviewer(plan):

    print("\n=== Approval Required ===")

    print(
        "Operation:",
        plan.request.action.value,
    )

    print(
        "Workspace:",
        plan.request.workspace,
    )

    print(
        "Digest:",
        plan.request.digest,
    )

    if isinstance(
        plan,
        PatchApproval,
    ):

        print("\nProposed patch:")

        print(plan.diff)

    elif isinstance(
        plan,
        TestApproval,
    ):

        print("Command: pytest")

        print(
            "Timeout:",
            plan.timeout_seconds,
        )

        print(
            "Memory limit:",
            plan.memory_mb,
        )

        print(
            "Output limit:",
            plan.max_output_bytes,
        )

        print(
            "Source digest:",
            plan.source_digest,
        )

    answer = input(
        "Approve this operation? [y/N]: "
    ).strip().lower()

    return answer == "y"


def print_suite(
    label,
    suite,
):

    print(f"\n=== {label} ===")

    if suite is None:

        print("Unavailable")

        return

    print(
        "Status:",
        suite.status.value,
    )

    for case in suite.cases:

        print(
            case.nodeid,
            case.outcome.value,
        )


def main():

    parser = ArgumentParser()

    parser.add_argument(
        "--live",
        action="store_true",
        help="use the configured real model",
    )

    arguments = parser.parse_args()

    with TemporaryDirectory(
        prefix="devagent-repair-",
    ) as directory:

        workspace = Path(directory)

        source = (
            workspace / "calculator.py"
        )

        tests = (
            workspace / "test_calculator.py"
        )

        source.write_text(
            ORIGINAL
        )

        tests.write_text(
            TEST_SOURCE
        )

        original_test_digest = sha256(
            tests.read_bytes()
        ).hexdigest()

        gate = ApprovalGate(
            workspace,
            CodingMode.REPAIR,
            uuid4(),
        )

        actions = ApprovedCodingActions(
            gate
        )

        if arguments.live:

            print("Mode: live model")

            proposer = ModelPatchProposer(
                CliProvider(workspace)
            )

        else:

            print("Mode: scripted model")

            proposer = ScriptedProposer()

        loop = RepairLoop(
            actions,
            proposer,
            reviewer,
            editable_files=(
                "calculator.py",
            ),
            max_attempts=3,
        )

        result = loop.run(
            "Fix the incorrect calculator addition "
            "implementation while preserving the "
            "function signature and existing tests."
        )

        print_suite(
            "Baseline Results",
            result.baseline,
        )

        print_suite(
            "Latest Results",
            result.latest,
        )

        print("\n=== Repair Summary ===")

        print(
            "Status:",
            result.status.value,
        )

        print(
            "Reason:",
            result.reason,
        )

        print(
            "Model attempts:",
            result.model_attempts,
        )

        print(
            "Applied patches:",
            result.applied_patches,
        )

        print(
            "Repair verified:",
            result.repair_verified,
        )

        print("\nFinal source:")

        print(
            source.read_text()
        )

        final_test_digest = sha256(
            tests.read_bytes()
        ).hexdigest()

        assert (
            final_test_digest
            == original_test_digest
        )

        print("Tests unchanged: True")

        print("\n=== Approval Audit ===")

        for event in gate.audit_events():

            print(
                event.action.value,
                event.state.value,
                event.request_id,
            )

        if not result.repair_verified:

            raise SystemExit(1)

        if not arguments.live:

            assert result.model_attempts == 2
            assert result.applied_patches == 2

        print(
            "\nPASS: autonomous repair workflow"
        )

    print(
        "\nTemporary workspace removed"
    )


if __name__ == "__main__":
    main()