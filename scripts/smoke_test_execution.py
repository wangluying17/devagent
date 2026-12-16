import json
import shutil

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from devagent.coding.patch import (
    PatchEngine,
    generate_diff,
)

from devagent.coding.test_execution import (
    SuiteStatus,
    build_test_feedback,
    compare_results,
    run_pytest,
)


TEST_SOURCE = """
import pytest

from calculator import (
    add,
    subtract,
    multiply,
    divide,
)


def test_add():
    assert add(2, 3) == 5


def test_subtract():
    assert subtract(5, 3) == 2


def test_multiply():
    assert multiply(4, 3) == 12


def test_divide():
    assert divide(9, 3) == 3


def test_divide_by_zero():
    with pytest.raises(ValueError):
        divide(1, 0)
""".lstrip()


def show_result(result):
    print("Status:", result.status.value)
    print("Total:", result.total)
    print("Passed:", result.passed)
    print("Failed:", result.failed)
    print("Errors:", result.errors)
    print("Skipped:", result.skipped)
    print("Not run:", result.not_run)
    print("Xpassed:", result.xpassed)

    if result.pass_rate is not None:
        print(
            "Pass rate:",
            f"{result.pass_rate:.2%}",
        )

    else:
        print("Pass rate: unavailable")

    print("Success:", result.success)

    if result.diagnostic:
        print(
            "Diagnostic:",
            result.diagnostic,
        )

    if result.sandbox is not None:
        print(
            "Exit code:",
            result.sandbox.exit_code,
        )

        print(
            "Duration:",
            f"{result.sandbox.duration_seconds:.3f}s",
        )

        print(
            "Image:",
            result.sandbox.image_id,
        )

        print(
            "Cleaned up:",
            result.sandbox.cleaned_up,
        )

    print("\n--- Structured feedback ---")

    print(
        json.dumps(
            json.loads(
                build_test_feedback(result)
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


def main():

    with TemporaryDirectory() as directory:

        workspace = Path(directory)

        source = workspace / "calculator.py"

        shutil.copyfile(
            "examples/calculator/calculator.py",
            source,
        )

        before = source.read_text(
            encoding="utf-8"
        )

        # normalize only the disposable copy
        if before and not before.endswith("\n"):
            before += "\n"

            source.write_text(
                before,
                encoding="utf-8",
            )

        test_file = (
            workspace / "test_calculator.py"
        )

        test_file.write_text(
            TEST_SOURCE,
            encoding="utf-8",
        )

        original_test_digest = sha256(
            test_file.read_bytes()
        ).hexdigest()

        print("=== Baseline Pytest ===")

        baseline = run_pytest(
            workspace
        )

        show_result(baseline)

        assert (
            baseline.status
            is SuiteStatus.FAILED
        )

        assert baseline.total == 5
        assert baseline.passed == 4
        assert baseline.failed == 1
        assert baseline.errors == 0

        assert baseline.pass_rate == 0.8

        failed = [
            case
            for case in baseline.cases
            if case.outcome.value == "failed"
        ]

        assert len(failed) == 1

        assert failed[0].nodeid.endswith(
            "::test_add"
        )

        assert (
            failed[0].exception
            == "AssertionError"
        )

        print(
            "\nPASS: structured failure captured"
        )

        print("\n=== Apply Patch ===")

        after = before.replace(
            "return a - b",
            "return a + b",
            1,
        )

        diff = generate_diff(
            "calculator.py",
            before,
            after,
        )

        print(diff)

        engine = PatchEngine(workspace)
        preview = engine.preview(diff)

        modified = engine.apply(
            preview,
            confirm=preview.digest,
        )

        print(
            "Modified files:",
            modified,
        )

        print("\n=== Candidate Pytest ===")

        candidate = run_pytest(
            workspace
        )

        show_result(candidate)

        assert candidate.success
        assert candidate.total == 5
        assert candidate.passed == 5

        assert candidate.pass_rate == 1.0

        print("\n=== Regression Comparison ===")

        comparison = compare_results(
            baseline,
            candidate,
        )

        print(
            json.dumps(
                asdict(comparison),
                indent=2,
            )
        )

        assert comparison.repair_verified
        assert comparison.same_image

        assert len(comparison.fixed) == 1
        assert comparison.regressed == ()
        assert comparison.removed == ()
        assert comparison.added == ()

        assert (
            sha256(
                test_file.read_bytes()
            ).hexdigest()
            == original_test_digest
        )

        print(
            "PASS: test content unchanged"
        )

        print(
            "PASS: repair verified without regression"
        )

    print("\nTemporary workspace removed")

    print(
        "PASS: structured test execution smoke test"
    )


if __name__ == "__main__":
    main()