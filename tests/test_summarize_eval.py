import csv
import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    "summarize_eval", Path(__file__).resolve().parents[1] / "scripts" / "summarize_eval.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

FIELDS = ["task_id", "mode", "trial", "exit_code", "task_success", "latency_seconds", "model_rounds", "tool_calls", "api_usage_complete", "actual_prompt_tokens", "actual_completion_tokens", "actual_total_tokens"]


def row(task="calculator", mode="baseline", trial="1", **changes):
    values = dict(task_id=task, mode=mode, trial=trial, exit_code="0", task_success="", latency_seconds="2.5", model_rounds="2", tool_calls="1", api_usage_complete="True", actual_prompt_tokens="10", actual_completion_tokens="2", actual_total_tokens="12")
    values.update(changes)
    return values


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_usage_validation_never_treats_failures_as_zero():
    valid = row()
    invalid = row("runtime", "hybrid", exit_code="1", actual_total_tokens="12")
    mismatch = row("career", "hybrid", actual_total_tokens="13")
    incomplete = row("calculator", "bm25", api_usage_complete="False")
    stats = module.summarize_rows([valid, invalid, mismatch, incomplete])
    assert stats["exit_success"] == {"n": 4, "success": 3, "rate": 0.75}
    assert stats["usage_complete_valid"] == 1
    assert stats["usage_flagged_complete"] == 3
    assert stats["usage_inconsistent"] == 1
    assert stats["measures"]["actual_total_tokens"] == {"n": 1, "mean": 12, "sum": 12}
    assert stats["task_quality"] == {"n": 0, "passed": 0, "rate": None, "unknown": 4}
    assert module.summarize_rows([invalid])["measures"]["actual_total_tokens"]["sum"] is None


def test_runs_and_pairs_are_isolated_by_experiment_and_task(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    rows = [row(), row(mode="hybrid", actual_prompt_tokens="8", actual_total_tokens="10", task_success="True"),
            row("runtime", "baseline", task_success="False"),
            row("runtime", "hybrid", exit_code="1", api_usage_complete="False", actual_prompt_tokens="", actual_completion_tokens="", actual_total_tokens="")]
    write_csv(first / "results.csv", [row()])
    write_csv(first / "results_recovered.csv", rows)
    write_csv(second / "results.csv", [row("career", "hybrid")])
    before = (first / "results.csv").read_bytes(), (first / "results_recovered.csv").read_bytes()
    result = module.summarize(tmp_path)
    assert result["first"]["source"] == "results_recovered.csv"
    assert result["second"]["source"] == "results.csv"
    assert result["first"]["overall"]["task_quality"] == {"n": 2, "passed": 1, "rate": 0.5, "unknown": 2}
    pair = result["first"]["matched_baseline"]["hybrid"]
    assert pair["candidate_pairs"] == 2 and pair["complete_pairs"] == 1
    assert pair["matched_tasks"] == [{"task_id": "calculator", "trial": "1"}]
    assert len(result["first"]["task_modes"]) == 4
    assert pair["baseline"]["measures"]["actual_total_tokens"]["sum"] == 12
    assert pair["comparison"]["measures"]["actual_total_tokens"]["sum"] == 10
    assert result["second"]["matched_baseline"]["hybrid"]["complete_pairs"] == 0
    assert before == ((first / "results.csv").read_bytes(), (first / "results_recovered.csv").read_bytes())


def test_reject_duplicate_run_keys_and_invalid_numbers(tmp_path):
    directory = tmp_path / "sample"
    directory.mkdir()
    write_csv(directory / "results.csv", [row(), row()])
    with pytest.raises(ValueError, match="duplicate"):
        module.summarize(tmp_path)
    assert module.parse_number("NaN") is None
    assert module.parse_number("-1", integer=True) is None


def test_unknown_exit_code_is_not_a_failed_sample():
    stats = module.summarize_rows([row(exit_code="unknown"), row(exit_code="-9")])
    assert stats["exit_success"] == {"n": 1, "success": 0, "rate": 0.0}
    assert stats["usage_complete_valid"] == 0
