from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from devagent.coding.approval import (
    ApprovalError,
    ApprovalGate,
)
from devagent.coding.approved_actions import (
    ApprovedCodingActions,
)
from devagent.coding.models import CodingMode
from devagent.coding.test_execution import (
    compare_results,
)


PATCH = (
    "--- a/calculator.py\n"
    "+++ b/calculator.py\n"
    "@@ -1,2 +1,2 @@\n"
    " def add(a, b):\n"
    "-    return a - b\n"
    "+    return a + b\n"
)


def request_human_approval(
    gate,
    request,
):

    print("\n=== Approval Required ===")

    print("Run:", request.run_id)
    print("Request:", request.request_id)
    print("Workspace:", request.workspace)
    print("Operation:", request.action.value)
    print("Digest:", request.digest)
    print("State:", request.state.value)

    answer = input(
        "\nApprove this operation? [y/N]: "
    ).strip().lower()

    if answer != "y":

        gate.deny(
            request.request_id
        )

        print("Operation denied")

        return False

    # only the interactive application can approve
    gate.approve(
        request.request_id,
        confirmation=request.confirmation,
    )

    print("Operation approved")

    return True


def print_suite(result):

    print("Status:", result.status.value)
    print("Success:", result.success)

    for case in result.cases:

        print(
            case.nodeid,
            case.outcome.value,
        )


def main():

    with TemporaryDirectory(
        prefix="devagent-approval-",
    ) as directory:

        workspace = Path(directory)

        calculator = workspace / "calculator.py"

        calculator.write_text(
            "def add(a, b):\n"
            "    return a - b\n"
        )

        (workspace / "test_calculator.py").write_text(
            "from calculator import add\n"
            "\n"
            "def test_add():\n"
            "    assert add(2, 3) == 5\n"
            "\n"
            "def test_zero():\n"
            "    assert add(4, 0) == 4\n"
        )

        gate = ApprovalGate(
            workspace,
            CodingMode.REPAIR,
            uuid4(),
        )

        actions = ApprovedCodingActions(gate)

        try:

            print("=== Baseline Tests ===")

            baseline_plan = actions.prepare_tests()

            if not request_human_approval(
                gate,
                baseline_plan.request,
            ):
                return

            baseline = actions.run_tests(
                baseline_plan
            )

            print_suite(baseline)

            assert baseline.status.value == "failed"

            print("\n=== Proposed Patch ===")

            patch_plan = actions.prepare_patch(PATCH)

            print(patch_plan.diff)

            print(
                "Preview digest:",
                patch_plan.preview_digest,
            )

            if not request_human_approval(
                gate,
                patch_plan.request,
            ):
                return

            actions.apply_patch(patch_plan)

            print("\nModified source:")

            print(
                calculator.read_text()
            )

            print("=== Regression Tests ===")

            candidate_plan = actions.prepare_tests()

            if not request_human_approval(
                gate,
                candidate_plan.request,
            ):
                return

            candidate = actions.run_tests(
                candidate_plan
            )

            print_suite(candidate)

            comparison = compare_results(
                baseline,
                candidate,
            )

            print(
                "\nFixed tests:",
                comparison.fixed,
            )

            print(
                "Repair verified:",
                comparison.repair_verified,
            )

            assert candidate.success
            assert comparison.repair_verified

            print(
                "\nPASS: approved repair workflow"
            )

        except ApprovalError as error:

            print("Approval refused:", error)

            raise

        finally:

            print("\n=== Approval Audit History ===")

            for event in gate.audit_events():

                print(
                    event.action.value,
                    event.state.value,
                    event.request_id,
                )

    print("\nTemporary workspace removed")


if __name__ == "__main__":
    main()