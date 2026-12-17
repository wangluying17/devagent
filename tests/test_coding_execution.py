import json
import os

from dataclasses import replace

import pytest

from devagent.coding import sandbox as sandbox_module

from devagent.coding.sandbox import (
    SandboxCommand,
    SandboxError,
    SandboxResult,
    SandboxStatus,
)

from devagent.coding.test_execution import (
    REPORT_PREFIX,
    CaseOutcome,
    SuiteStatus,
    build_test_feedback,
    compare_results,
    interpret_result,
    run_pytest,
)


IMAGE_ID = "sha256:" + "a" * 64


def case(
    nodeid="test_app.py::test_add",
    outcome="passed",
    *,
    phase=None,
):
    if phase is None:
        phase = {
            "error": "setup",
            "not_run": "",
        }.get(
            outcome,
            "call",
        )

    return {
        "nodeid": nodeid,
        "outcome": outcome,
        "phase": phase,
        "exception": (
            "AssertionError"
            if outcome == "failed"
            else ""
        ),
        "detail": (
            "expected 5, got -1"
            if outcome == "failed"
            else ""
        ),
    }


def payload(
    cases,
    code,
    *,
    collection=None,
    finished=True,
):
    return {
        "version": 1,
        "exit_code": code,
        "collection_finished": finished,
        "cases": cases,
        "collection": collection or [],
    }


def sandbox_result(
    value,
    code,
    *,
    image_id=IMAGE_ID,
):
    output = (
        REPORT_PREFIX
        + json.dumps(value)
        + "\n"
    )

    return SandboxResult(
        status=SandboxStatus.COMPLETED,
        exit_code=code,
        duration_seconds=0.2,
        image_id=image_id,
        container_name="synthetic-container",
        output=output,
        output_bytes=len(
            output.encode("utf-8")
        ),
        oom_killed=False,
        cleaned_up=True,
    )


def suite(
    cases,
    code,
    *,
    collection=None,
    image_id=IMAGE_ID,
):
    return interpret_result(
        sandbox_result(
            payload(
                cases,
                code,
                collection=collection,
            ),
            code,
            image_id=image_id,
        )
    )


@pytest.mark.parametrize(
    "code,outcomes,collection,status",
    [
        (
            0,
            ["passed"],
            [],
            SuiteStatus.PASSED,
        ),
        (
            0,
            ["skipped"],
            [],
            SuiteStatus.INCOMPLETE,
        ),
        (
            0,
            ["xpassed"],
            [],
            SuiteStatus.INCOMPLETE,
        ),
        (
            0,
            ["not_run"],
            [],
            SuiteStatus.INCOMPLETE,
        ),
        (
            1,
            ["failed"],
            [],
            SuiteStatus.FAILED,
        ),
        (
            1,
            ["error"],
            [],
            SuiteStatus.FAILED,
        ),
        (
            2,
            [],
            [
                case(
                    "test_broken.py",
                    "error",
                    phase="collect",
                )
            ],
            SuiteStatus.COLLECTION_ERROR,
        ),
        (
            2,
            [],
            [],
            SuiteStatus.INTERRUPTED,
        ),
        (
            3,
            [],
            [],
            SuiteStatus.INTERNAL_ERROR,
        ),
        (
            4,
            [],
            [],
            SuiteStatus.USAGE_ERROR,
        ),
        (
            5,
            [],
            [],
            SuiteStatus.NO_TESTS,
        ),
        (
            5,
            [],
            [
                case(
                    "test_skipped.py",
                    "skipped",
                    phase="collect",
                )
            ],
            SuiteStatus.INCOMPLETE,
        ),
    ],
)
def test_suite_classification(
    code,
    outcomes,
    collection,
    status,
):
    cases = [
        case(
            f"test_app.py::test_{index}",
            outcome,
        )
        for index, outcome
        in enumerate(outcomes)
    ]

    result = suite(
        cases,
        code,
        collection=collection,
    )

    assert result.status is status

    assert result.success is (
        status is SuiteStatus.PASSED
    )

    assert result.total == len(cases)

    if not cases:
        assert result.pass_rate is None


@pytest.mark.parametrize(
    "kind",
    [
        "missing",
        "duplicate",
        "bad_json",
        "overflow",
        "version",
        "exit_mismatch",
        "duplicate_node",
        "bad_phase",
        "contradiction",
        "empty_success",
        "unfinished",
        "duplicate_key",
        "bad_outcome",
        "too_many_cases",
        "oversized",
    ],
)
def test_invalid_reports(kind):
    value = payload(
        [case()],
        0,
    )

    result = sandbox_result(
        value,
        0,
    )

    if kind == "missing":
        result = replace(
            result,
            output="unstructured output",
        )

    elif kind == "duplicate":
        result = replace(
            result,
            output=result.output * 2,
        )

    elif kind == "bad_json":
        result = replace(
            result,
            output=REPORT_PREFIX + "{",
        )

    elif kind == "duplicate_key":
        result = replace(
            result,
            output=(
                REPORT_PREFIX
                + '{"version":1,"version":1}'
            ),
        )

    elif kind == "oversized":
        result = replace(
            result,
            output=(
                REPORT_PREFIX
                + "x" * (96 * 1024 + 1)
            ),
        )

    else:
        if kind == "overflow":
            value = {
                "version": 1,
                "overflow": True,
            }

        elif kind == "version":
            value["version"] = 2

        elif kind == "exit_mismatch":
            value["exit_code"] = 1

        elif kind == "duplicate_node":
            value["cases"].append(case())

        elif kind == "bad_phase":
            value["cases"][0][
                "phase"
            ] = "collect"

        elif kind == "contradiction":
            value["cases"] = [
                case(outcome="failed")
            ]

        elif kind == "empty_success":
            value["cases"] = []

        elif kind == "unfinished":
            value[
                "collection_finished"
            ] = False

        elif kind == "bad_outcome":
            value["cases"][0][
                "outcome"
            ] = "unknown"

        elif kind == "too_many_cases":
            value["cases"] = [
                case(
                    f"test_app.py::test_{index}"
                )
                for index in range(201)
            ]

        result = sandbox_result(
            value,
            0,
        )

    parsed = interpret_result(result)

    assert (
        parsed.status
        is SuiteStatus.INVALID_REPORT
    )

    assert not parsed.success
    assert parsed.pass_rate is None


@pytest.mark.parametrize(
    "changes,expected",
    [
        (
            {
                "status": SandboxStatus.TIMEOUT,
                "exit_code": None,
            },
            SuiteStatus.TIMEOUT,
        ),
        (
            {
                "status": SandboxStatus.OUTPUT_LIMIT,
                "exit_code": None,
            },
            SuiteStatus.OUTPUT_LIMIT,
        ),
        (
            {
                "exit_code": 137,
                "oom_killed": True,
            },
            SuiteStatus.OOM,
        ),
        (
            {
                "cleaned_up": False,
            },
            SuiteStatus.INFRASTRUCTURE_ERROR,
        ),
        (
            {
                "exit_code": None,
            },
            SuiteStatus.INVALID_REPORT,
        ),
    ],
)
def test_execution_status_priority(
    changes,
    expected,
):
    original = sandbox_result(
        payload(
            [case()],
            0,
        ),
        0,
    )

    result = interpret_result(
        replace(
            original,
            **changes,
        )
    )

    assert result.status is expected
    assert not result.success


def test_verified_repair():
    baseline = suite(
        [
            case("test_a", "failed"),
            case("test_b"),
        ],
        1,
    )

    candidate = suite(
        [
            case("test_a"),
            case("test_b"),
        ],
        0,
    )

    comparison = compare_results(
        baseline,
        candidate,
    )

    assert comparison.fixed == (
        "test_a",
    )

    assert comparison.regressed == ()
    assert comparison.removed == ()
    assert comparison.added == ()

    assert comparison.same_image
    assert comparison.repair_verified
    assert comparison.blockers == ()

    assert (
        comparison.pass_rate_change
        == 0.5
    )


@pytest.mark.parametrize(
    "kind,blocker",
    [
        (
            "regression",
            "regression_detected",
        ),
        (
            "removed",
            "test_set_changed",
        ),
        (
            "added",
            "test_set_changed",
        ),
        (
            "changed_image",
            "image_changed",
        ),
        (
            "skipped",
            "candidate_not_passed",
        ),
        (
            "incomplete_baseline",
            "baseline_incomplete",
        ),
    ],
)
def test_repair_rejected(
    kind,
    blocker,
):
    baseline_cases = [
        case("test_a", "failed"),
        case("test_b"),
    ]

    candidate_cases = [
        case("test_a"),
        case("test_b"),
    ]

    candidate_code = 0
    candidate_image = IMAGE_ID

    if kind == "regression":
        candidate_cases[1] = case(
            "test_b",
            "failed",
        )

        candidate_code = 1

    elif kind == "removed":
        candidate_cases.pop()

    elif kind == "added":
        candidate_cases.append(
            case("test_c")
        )

    elif kind == "changed_image":
        candidate_image = (
            "sha256:" + "b" * 64
        )

    elif kind == "skipped":
        candidate_cases[1] = case(
            "test_b",
            "skipped",
        )

    elif kind == "incomplete_baseline":
        baseline_cases[1] = case(
            "test_b",
            "skipped",
        )

    baseline = suite(
        baseline_cases,
        1,
    )

    candidate = suite(
        candidate_cases,
        candidate_code,
        image_id=candidate_image,
    )

    comparison = compare_results(
        baseline,
        candidate,
    )

    assert not comparison.repair_verified

    assert blocker in comparison.blockers


def test_feedback_is_bounded():
    cases = [
        case(
            f"test_app.py::test_{index}",
            "failed",
        )
        for index in range(15)
    ]

    result = suite(
        cases,
        1,
    )

    feedback = json.loads(
        build_test_feedback(result)
    )

    assert feedback["status"] == "failed"

    assert (
        feedback["summary"]["failed"]
        == 15
    )

    assert len(feedback["issues"]) == 10

    assert feedback["omitted_issues"] == 5

    assert (
        feedback["issues"][0]["exception"]
        == "AssertionError"
    )

    assert "untrusted" in feedback["notice"]
    assert "output" not in feedback


def test_run_pytest_dispatch(tmp_path):
    class FakeSandbox:

        def run(
            self,
            workspace,
            command,
            *,
            limits,
        ):
            assert workspace == tmp_path
            assert command is SandboxCommand.PYTEST

            assert (
                limits.max_output_bytes
                == 262144
            )

            return sandbox_result(
                payload(
                    [case()],
                    0,
                ),
                0,
            )

    result = run_pytest(
        tmp_path,
        sandbox=FakeSandbox(),
    )

    assert result.success


def test_run_pytest_infrastructure_error(
    tmp_path,
):
    class BrokenSandbox:

        def run(self, *args, **kwargs):
            raise SandboxError(
                "image unavailable"
            )

    result = run_pytest(
        tmp_path,
        sandbox=BrokenSandbox(),
    )

    assert (
        result.status
        is SuiteStatus.INFRASTRUCTURE_ERROR
    )

    assert (
        result.diagnostic
        == "image unavailable"
    )

    assert not result.success


def test_fixed_pytest_command():
    arguments = sandbox_module._python_arguments(
        SandboxCommand.PYTEST,
        None,
    )

    assert arguments == [
        "-I",
        "-u",
        "-B",
        "/opt/devagent/runner.py",
    ]

    with pytest.raises(SandboxError):
        sandbox_module._python_arguments(
            SandboxCommand.PYTEST,
            "other.py",
        )


def test_image_allowlist():
    client = object.__new__(
        sandbox_module.DockerClient
    )

    with pytest.raises(
        SandboxError,
        match="unsupported sandbox image",
    ):
        client.image_id(
            "untrusted-image:latest"
        )


# real container execution is opt-in


real_docker = pytest.mark.skipif(
    os.environ.get(
        "DEVAGENT_DOCKER_INTEGRATION"
    ) != "1",
    reason="real docker integration is opt-in",
)


@real_docker
@pytest.mark.parametrize(
    "source,status,outcome",
    [
        (
            "def test_ok():\n"
            "    assert 1 + 1 == 2\n",
            SuiteStatus.PASSED,
            CaseOutcome.PASSED,
        ),
        (
            "def test_bad():\n"
            "    assert 1 == 2\n",
            SuiteStatus.FAILED,
            CaseOutcome.FAILED,
        ),
        (
            "import pytest\n"
            "@pytest.fixture\n"
            "def broken():\n"
            "    raise RuntimeError('setup')\n"
            "def test_setup(broken):\n"
            "    pass\n",
            SuiteStatus.FAILED,
            CaseOutcome.ERROR,
        ),
        (
            "import pytest\n"
            "@pytest.fixture\n"
            "def broken():\n"
            "    yield 1\n"
            "    raise RuntimeError('teardown')\n"
            "def test_teardown(broken):\n"
            "    assert broken == 1\n",
            SuiteStatus.FAILED,
            CaseOutcome.ERROR,
        ),
        (
            "import pytest\n"
            "def test_skip():\n"
            "    pytest.skip('not available')\n",
            SuiteStatus.INCOMPLETE,
            CaseOutcome.SKIPPED,
        ),
        (
            "value = 1\n",
            SuiteStatus.NO_TESTS,
            None,
        ),
        (
            "def test_invalid(:\n"
            "    pass\n",
            SuiteStatus.COLLECTION_ERROR,
            None,
        ),
        (
            "import pytest\n"
            "@pytest.mark.xfail\n"
            "def test_expected_failure():\n"
            "    assert False\n",
            SuiteStatus.INCOMPLETE,
            CaseOutcome.SKIPPED,
        ),
        (
            "import pytest\n"
            "@pytest.mark.xfail\n"
            "def test_unexpected_pass():\n"
            "    assert True\n",
            SuiteStatus.INCOMPLETE,
            CaseOutcome.XPASSED,
        ),
    ],
)
def test_real_pytest_execution(
    tmp_path,
    source,
    status,
    outcome,
):
    (tmp_path / "test_app.py").write_text(
        source,
        encoding="utf-8",
    )

    result = run_pytest(
        tmp_path
    )

    assert result.status is status, (
        result.diagnostic,
        result.sandbox.output
        if result.sandbox
        else "",
    )

    assert result.sandbox is not None
    assert result.sandbox.cleaned_up

    if outcome is None:
        assert result.total == 0

    else:
        assert result.total == 1

        assert (
            result.cases[0].outcome
            is outcome
        )


@real_docker
def test_real_pytest_missing_report(tmp_path):
    (tmp_path / "test_app.py").write_text(
        "import os\n"
        "def test_abort():\n"
        "    os._exit(0)\n",
        encoding="utf-8",
    )

    result = run_pytest(
        tmp_path
    )

    assert (
        result.status
        is SuiteStatus.INVALID_REPORT
    )

    assert not result.success

    assert result.sandbox is not None
    assert result.sandbox.cleaned_up