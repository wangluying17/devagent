import ast

from dataclasses import replace
from pathlib import Path

import pytest

from devagent.coding.benchmark import (
    BENCHMARK_TASKS,
    ApiUsage,
    UsageLedger,
    evaluate_trial,
    expected_nodeids,
    parse_cli_usage,
    summarize,
)
from devagent.coding.sandbox import (
    SandboxResult,
    SandboxStatus,
)
from devagent.coding.test_execution import (
    CaseOutcome,
    CaseResult,
    SuiteResult,
    SuiteStatus,
)


COMPLETE_USAGE = (
    "Model rounds: 1\n"
    "API usage coverage: 1/1 rounds\n"
    "Actual API prompt tokens: 1000\n"
    "Actual API completion tokens: 200\n"
    "Actual API total tokens: 1200\n"
)


@pytest.fixture
def task():

    return BENCHMARK_TASKS[0]


def test_unique_task_ids():

    ids = [
        task.task_id
        for task in BENCHMARK_TASKS
    ]

    assert len(ids) == 6
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize(
    "task",
    BENCHMARK_TASKS,
    ids=lambda item: item.task_id,
)
def test_valid_fixture_sources(task):

    ast.parse(
        task.buggy_source
    )

    ast.parse(
        task.reference_source
    )

    ast.parse(
        task.public_tests
    )

    ast.parse(
        task.holdout_tests
    )

    assert (
        task.buggy_source
        != task.reference_source
    )

    assert len(
        expected_nodeids(
            "test_public.py",
            task.public_tests,
        )
    ) == 2

    assert len(
        expected_nodeids(
            "test_holdout.py",
            task.holdout_tests,
        )
    ) == 4


def test_complete_usage():

    assert parse_cli_usage(
        COMPLETE_USAGE
    ) == ApiUsage(
        1000,
        200,
        1200,
    )


def test_partial_execution_complete_usage():

    stderr = (
        "Partial API usage coverage: 1/1 rounds\n"
        "Partial API prompt tokens: 1000\n"
        "Partial API completion tokens: 200\n"
        "Partial API total tokens: 1200\n"
    )

    assert parse_cli_usage(
        stderr
    ) == ApiUsage(
        1000,
        200,
        1200,
    )


@pytest.mark.parametrize(
    "stderr",
    [
        "",
        "API usage coverage: 0/1 rounds\n",
        COMPLETE_USAGE.replace(
            "1/1",
            "1/2",
        ),
        COMPLETE_USAGE.replace(
            "1200",
            "999",
        ),
        COMPLETE_USAGE.replace(
            "Actual API prompt tokens: 1000\n",
            "",
        ),
        COMPLETE_USAGE + COMPLETE_USAGE,
    ],
)
def test_invalid_usage(stderr):

    assert parse_cli_usage(
        stderr
    ) is None


def test_empty_usage_ledger():

    ledger = UsageLedger()

    assert ledger.attempted == 0
    assert ledger.complete == 0
    assert ledger.known_total is None
    assert ledger.actual_total is None


def test_complete_usage_ledger():

    ledger = UsageLedger(
        observations=[
            ApiUsage(100, 20, 120),
            ApiUsage(200, 40, 240),
        ],
    )

    assert ledger.attempted == 2
    assert ledger.complete == 2
    assert ledger.actual_total == 360


def test_incomplete_usage_ledger():

    ledger = UsageLedger(
        observations=[
            ApiUsage(100, 20, 120),
            None,
        ],
    )

    assert ledger.attempted == 2
    assert ledger.complete == 1

    assert ledger.known_total == 120
    assert ledger.actual_total is None


def fake_suite(
    workspace,
    task,
    *,
    fail_holdout=False,
):

    workspace = Path(workspace)

    source = (
        workspace / "solution.py"
    ).read_text()

    holdout = (
        workspace / "test_holdout.py"
    ).exists()

    filename = (
        "test_holdout.py"
        if holdout
        else "test_public.py"
    )

    test_source = (
        task.holdout_tests
        if holdout
        else task.public_tests
    )

    nodeids = sorted(
        expected_nodeids(
            filename,
            test_source,
        )
    )

    repaired = (
        source == task.reference_source
    )

    cases = []

    for index, nodeid in enumerate(
        nodeids
    ):

        passed = (
            index != 0
            or (
                repaired
                and not (
                    holdout
                    and fail_holdout
                )
            )
        )

        cases.append(
            CaseResult(
                nodeid=nodeid,

                outcome=(
                    CaseOutcome.PASSED
                    if passed
                    else CaseOutcome.FAILED
                ),

                phase="call",

                exception=(
                    ""
                    if passed
                    else "AssertionError"
                ),

                detail=(
                    ""
                    if passed
                    else "synthetic failure"
                ),
            )
        )

    success = all(
        case.outcome
        is CaseOutcome.PASSED
        for case in cases
    )

    sandbox = SandboxResult(
        status=SandboxStatus.COMPLETED,
        exit_code=0 if success else 1,
        duration_seconds=0.01,
        image_id="sha256:" + "a" * 64,
        container_name="synthetic-container",
        output="",
        output_bytes=0,
        oom_killed=False,
        cleaned_up=True,
    )

    return SuiteResult(
        status=(
            SuiteStatus.PASSED
            if success
            else SuiteStatus.FAILED
        ),
        sandbox=sandbox,
        cases=tuple(cases),
        collection=(),
        diagnostic="",
    )


def test_scripted_trial_verified(
    task,
    monkeypatch,
):

    calls = []

    def fake_run(
        workspace,
        *,
        limits,
    ):

        calls.append(
            workspace
        )

        return fake_suite(
            workspace,
            task,
        )

    monkeypatch.setattr(
        "devagent.coding.approved_actions.run_pytest",
        fake_run,
    )

    record = evaluate_trial(
        task,
        trial=1,
        mode="scripted",
        reviewer=lambda plan: True,
    )

    assert record.status == "verified"
    assert record.public_verified
    assert record.verified

    assert record.model_attempts == 1
    assert record.applied_patches == 1

    assert record.baseline_cases == 2
    assert record.candidate_cases == 2
    assert record.holdout_cases == 4

    assert record.api_call_attempts == 0
    assert record.actual_api_total_tokens is None

    assert len(calls) == 3

    # public and holdout are separate workspaces
    assert calls[0] == calls[1]
    assert calls[2] != calls[0]

    # temporary workspaces are removed
    assert not calls[0].exists()
    assert not calls[2].exists()


def test_holdout_failure(
    task,
    monkeypatch,
):

    def fake_run(
        workspace,
        *,
        limits,
    ):

        return fake_suite(
            workspace,
            task,
            fail_holdout=True,
        )

    monkeypatch.setattr(
        "devagent.coding.approved_actions.run_pytest",
        fake_run,
    )

    record = evaluate_trial(
        task,
        trial=1,
        mode="scripted",
        reviewer=lambda plan: True,
    )

    assert record.public_verified
    assert not record.verified

    assert (
        record.status
        == "holdout_failed"
    )


def test_holdout_approval_denied(
    task,
    monkeypatch,
):

    def fake_run(
        workspace,
        *,
        limits,
    ):

        return fake_suite(
            workspace,
            task,
        )

    monkeypatch.setattr(
        "devagent.coding.approved_actions.run_pytest",
        fake_run,
    )

    def reviewer(plan):

        return (
            Path(
                plan.request.workspace
            ).name
            != "holdout"
        )

    record = evaluate_trial(
        task,
        trial=1,
        mode="scripted",
        reviewer=reviewer,
    )

    assert record.public_verified
    assert not record.verified
    assert record.status == "holdout_denied"


def test_baseline_denied(
    task,
):

    record = evaluate_trial(
        task,
        trial=1,
        mode="scripted",
        reviewer=lambda plan: False,
    )

    assert not record.public_verified
    assert not record.verified

    assert (
        record.status
        == "approval_denied"
    )

    assert record.holdout_status is None


def test_summary(
    task,
    monkeypatch,
):

    def fake_run(
        workspace,
        *,
        limits,
    ):

        return fake_suite(
            workspace,
            task,
        )

    monkeypatch.setattr(
        "devagent.coding.approved_actions.run_pytest",
        fake_run,
    )

    success = evaluate_trial(
        task,
        trial=1,
        mode="scripted",
        reviewer=lambda plan: True,
    )

    failure = replace(
        success,
        trial=2,
        status="holdout_failed",
        verified=False,
        holdout_status="failed",
    )

    summary = summarize(
        [success, failure]
    )

    assert summary["total_runs"] == 2

    assert (
        summary["verified_runs"]
        == 1
    )

    assert (
        summary["verified_repair_rate"]
        == 0.5
    )

    assert (
        summary["public_repair_rate"]
        == 1.0
    )

    assert (
        summary["actual_api_total_tokens"]
        is None
    )


def test_summary_preserves_unknown_usage(
    task,
):

    base = evaluate_trial(
        task,
        trial=1,
        mode="scripted",
        reviewer=lambda plan: False,
    )

    first = replace(
        base,
        mode="live",
        api_call_attempts=1,
        api_usage_complete=1,
        known_api_total_tokens=500,
        actual_api_total_tokens=500,
    )

    second = replace(
        base,
        mode="live",
        api_call_attempts=1,
        api_usage_complete=0,
        known_api_total_tokens=None,
        actual_api_total_tokens=None,
    )

    summary = summarize(
        [first, second]
    )

    assert (
        summary["api_call_attempts"]
        == 2
    )

    assert (
        summary["api_usage_complete"]
        == 1
    )

    assert (
        summary["known_api_total_tokens"]
        == 500
    )

    assert (
        summary["actual_api_total_tokens"]
        is None
    )


def test_empty_summary():

    summary = summarize([])

    assert summary["total_runs"] == 0

    assert (
        summary["verified_repair_rate"]
        is None
    )

    assert (
        summary["actual_api_total_tokens"]
        is None
    )

@pytest.mark.parametrize("proposal_format", ["diff", "structured"])
def test_scripted_benchmark_records_proposal_format(task, monkeypatch, proposal_format):
    monkeypatch.setattr("devagent.coding.approved_actions.run_pytest",
                        lambda workspace, *, limits: fake_suite(workspace, task))
    record = evaluate_trial(task, trial=1, mode="scripted", proposal_format=proposal_format,
                            reviewer=lambda plan: True)
    assert record.verified and record.proposal_format == proposal_format
    assert record.mode == "scripted" and record.api_call_attempts == 0
    assert record.actual_api_total_tokens is None
    summary = summarize([record])
    assert summary["proposal_format"] == proposal_format and summary["mode"] == "scripted"


def test_benchmark_summary_rejects_mixed_proposal_formats(task):
    base = evaluate_trial(task, trial=1, mode="scripted", reviewer=lambda plan: False)
    with pytest.raises(ValueError):
        summarize([base, replace(base, trial=2, proposal_format="structured")])


@pytest.mark.parametrize("usage", [None, ApiUsage(100, 20, 120)])
def test_live_structured_uses_isolated_model_input_and_usage(task, monkeypatch, usage):
    import json

    requests = []
    class FakeBenchmarkProvider:
        def __init__(self, workspace, ledger):
            self.ledger = ledger

        def complete(self, messages, *, tools, tool_choice):
            assert tools is None and tool_choice is None
            requests.append(messages)
            self.ledger.observations.append(usage)
            return {"role": "assistant", "content": json.dumps({
                "path": "solution.py", "source": task.reference_source,
            })}

    monkeypatch.setattr("devagent.coding.benchmark.BenchmarkCliProvider", FakeBenchmarkProvider)
    monkeypatch.setattr("devagent.coding.approved_actions.run_pytest",
                        lambda workspace, *, limits: fake_suite(workspace, task))
    record = evaluate_trial(task, trial=1, mode="live", proposal_format="structured",
                            reviewer=lambda plan: True)
    assert record.verified and record.mode == "live" and record.proposal_format == "structured"
    assert len(requests) == 1
    prompt = json.dumps(requests[0], ensure_ascii=False)
    assert task.reference_source not in prompt
    assert task.holdout_tests not in prompt
    assert record.api_call_attempts == 1
    assert record.api_usage_complete == (1 if usage else 0)
    assert record.actual_api_total_tokens == (120 if usage else None)
    summary = summarize([record])
    assert summary["proposal_format"] == "structured" and summary["mode"] == "live"
    assert summary["actual_api_total_tokens"] == (120 if usage else None)
