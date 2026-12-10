import csv
import sys
from types import SimpleNamespace

from pathlib import Path

import pytest


sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / "scripts"
    ),
)

from eval_agent import complete_usage, run_case
from recover_eval_usage import recover_file


@pytest.mark.parametrize(
    "text, expected",
    [
        ("API usage coverage: 3/3 rounds", True),
        ("API usage coverage: 3/3", True),
        ("API usage coverage: 2/3 rounds", False),
        ("API usage coverage: 0/0 rounds", False),
        ("API usage coverage: 0/3 rounds", False),
        ("API usage coverage: 4/3 rounds", False),
        ("Actual API usage: unavailable", False),
        ("", False),
    ],
)
def test_complete_usage(text, expected):

    assert complete_usage(text) is expected


def test_recover_existing_usage(tmp_path):

    original = (
        "task_id,exit_code,metrics_file,api_usage_complete,"
        "actual_prompt_tokens,actual_completion_tokens,actual_total_tokens\n"
        "success,0,success_metrics.txt,False,,,\n"
        "failure,1,failure_metrics.txt,False,,,\n"
    )
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(original, encoding="utf-8")
    metrics = (
        "API usage coverage: 1/1 rounds\n"
        "Actual API prompt tokens: 100\n"
        "Actual API completion tokens: 20\n"
        "Actual API total tokens: 120\n"
    )
    (tmp_path / "success_metrics.txt").write_text(metrics, encoding="utf-8")
    (tmp_path / "failure_metrics.txt").write_text(metrics, encoding="utf-8")

    assert recover_file(csv_path) == (2, 1)
    assert csv_path.read_text(encoding="utf-8") == original
    with (tmp_path / "results_recovered.csv").open(encoding="utf-8", newline="") as stream:
        success, failure = list(csv.DictReader(stream))
    assert success["api_usage_complete"] == "True"
    assert [success[field] for field in (
        "actual_prompt_tokens", "actual_completion_tokens", "actual_total_tokens"
    )] == ["100", "20", "120"]
    assert failure["api_usage_complete"] == "False"
    assert failure["actual_total_tokens"] == ""


@pytest.mark.parametrize("stderr, expected", [
    ("Error: Execution failed\n", ("", None, "", None)),
    (
        "Failure type: ContextBudgetExceeded\n"
        "Failure type: RuntimeError\n"
        "Failure type: ContextBudgetExceeded\n"
        "Partial attempted model rounds: 2\n"
        "Partial completed model rounds: 2\n"
        "Partial completed tool calls: 3\n"
        "Partial estimated input tokens: 999\n"
        "Partial API usage coverage: 1/2 rounds\n"
        "Partial API prompt tokens: 100\n"
        "Partial API completion tokens: 20\n"
        "Partial API total tokens: 120\n",
        ("ContextBudgetExceeded, RuntimeError", 2, "1/2", 100),
    ),
])
def test_failed_case_partial_metrics(tmp_path, monkeypatch, stderr, expected):

    monkeypatch.setattr(
        "eval_agent.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(stdout="", stderr=stderr, returncode=1),
    )
    case = {"id": "runtime", "task": "task", "workspace": ".", "skill": None}
    row = run_case(case, "baseline", 1, tmp_path)
    assert (row["failure_type"], row["partial_attempted_rounds"],
            row["partial_api_usage_coverage"], row["partial_prompt_tokens"]) == expected
    assert row["api_usage_complete"] is False
    assert row["actual_prompt_tokens"] is None
    assert row["actual_completion_tokens"] is None
    assert row["actual_total_tokens"] is None
    if expected[1] is not None:
        assert row["partial_completed_rounds"] == 2
        assert row["partial_tool_calls"] == 3
        assert row["partial_estimated_input_tokens"] == 999
        assert row["partial_completion_tokens"] == 20
        assert row["partial_total_tokens"] == 120


def test_success_case_complete_usage(tmp_path, monkeypatch):

    stderr = (
        "API usage coverage: 1/1 rounds\n"
        "Actual API prompt tokens: 100\n"
        "Actual API completion tokens: 20\n"
        "Actual API total tokens: 120\n"
    )
    monkeypatch.setattr(
        "eval_agent.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(stdout="answer", stderr=stderr, returncode=0),
    )
    case = {"id": "runtime", "task": "task", "workspace": ".", "skill": None}
    row = run_case(case, "baseline", 1, tmp_path)
    assert row["api_usage_complete"] is True
    assert (row["actual_prompt_tokens"], row["actual_completion_tokens"],
            row["actual_total_tokens"]) == (100, 20, 120)
    assert row["partial_prompt_tokens"] is None
