"""Summarize recovered evaluation results without altering experiment files."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


TOKEN_FIELDS = ("actual_prompt_tokens", "actual_completion_tokens", "actual_total_tokens")
MEASURES = ("model_rounds", "tool_calls", "latency_seconds", *TOKEN_FIELDS)


def parse_number(value, integer=False):
    try:
        number = int(value) if integer else float(value)
        if number < 0 or not math.isfinite(number):
            return None
        return number
    except (ValueError, TypeError, OverflowError):
        return None


def parse_bool(value):
    value = (value or "").strip().lower()
    if value in {"true", "1", "yes", "pass", "passed"}:
        return True
    if value in {"false", "0", "no", "fail", "failed"}:
        return False
    return None


def parse_exit_code(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def load_experiments(root):
    """Load one CSV per experiment, preferring recovered data."""
    if not root.is_dir():
        raise ValueError("Evaluation directory does not exist")
    result = {}
    for directory in sorted(p for p in root.iterdir() if p.is_dir()):
        recovered, original = directory / "results_recovered.csv", directory / "results.csv"
        path = recovered if recovered.is_file() else original
        if not path.is_file():
            continue
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        seen = set()
        for row in rows:
            key = tuple(row.get(field, "") for field in ("task_id", "mode", "trial"))
            if not all(key) or key in seen:
                raise ValueError(f"Missing or duplicate run key in {directory.name}")
            seen.add(key)
        result[directory.name] = {"source": path.name, "rows": rows}
    return result


def valid_usage(row):
    if row.get("exit_code") != "0" or parse_bool(row.get("api_usage_complete")) is not True:
        return None
    values = tuple(parse_number(row.get(field), integer=True) for field in TOKEN_FIELDS)
    if any(value is None for value in values) or values[0] + values[1] != values[2]:
        return None
    return dict(zip(TOKEN_FIELDS, values))


def summarize_rows(rows):
    exits = [code for row in rows if (code := parse_exit_code(row.get("exit_code"))) is not None]
    quality = [parse_bool(row.get("task_success")) for row in rows]
    measured_quality = [item for item in quality if item is not None]
    measures = {}
    for field in MEASURES:
        if field in TOKEN_FIELDS:
            values = [usage[field] for row in rows if (usage := valid_usage(row)) is not None]
        else:
            values = [n for row in rows if (n := parse_number(row.get(field), integer=field != "latency_seconds")) is not None]
        measures[field] = {"n": len(values), "mean": mean(values) if values else None, "sum": sum(values) if values else None}
    successes = sum(value == 0 for value in exits)
    passed = sum(value is True for value in measured_quality)
    return {
        "runs": len(rows),
        "exit_success": {"n": len(exits), "success": successes, "rate": successes / len(exits) if exits else None},
        "task_quality": {"n": len(measured_quality), "passed": passed, "rate": passed / len(measured_quality) if measured_quality else None, "unknown": len(rows) - len(measured_quality)},
        "usage_complete_valid": measures["actual_total_tokens"]["n"],
        "usage_flagged_complete": sum(parse_bool(row.get("api_usage_complete")) is True for row in rows),
        "usage_inconsistent": sum(
            1 for row in rows
            if row.get("exit_code") == "0"
            and parse_bool(row.get("api_usage_complete")) is True
            and all(parse_number(row.get(field), integer=True) is not None for field in TOKEN_FIELDS)
            and sum(parse_number(row.get(field), integer=True) for field in TOKEN_FIELDS[:2])
            != parse_number(row.get(TOKEN_FIELDS[2]), integer=True)
        ),
        "measures": measures,
    }


def paired(rows, mode):
    index = {(row["task_id"], row["trial"], row["mode"]): row for row in rows}
    candidates = sorted({(row["task_id"], row["trial"]) for row in rows if row["mode"] == mode})
    matches = []
    for task, trial in candidates:
        baseline = index.get((task, trial, "baseline"))
        comparison = index.get((task, trial, mode))
        if baseline is not None and valid_usage(baseline) is not None and valid_usage(comparison) is not None:
            matches.append((baseline, comparison))
    return {
        "candidate_pairs": sum((task, trial, "baseline") in index for task, trial in candidates),
        "complete_pairs": len(matches),
        "matched_tasks": [{"task_id": a["task_id"], "trial": a["trial"]} for a, _ in matches],
        "baseline": summarize_rows([a for a, _ in matches]),
        "comparison": summarize_rows([b for _, b in matches]),
    }


def summarize(root):
    experiments = load_experiments(root)
    result = {}
    for name, experiment in experiments.items():
        rows = experiment["rows"]
        modes = sorted({row["mode"] for row in rows})
        grouped = defaultdict(list)
        task_modes = defaultdict(list)
        for row in rows:
            grouped[(row["task_id"], row["mode"], row["trial"])].append(row)
            task_modes[(row["task_id"], row["mode"])].append(row)
        result[name] = {
            "source": experiment["source"],
            "overall": summarize_rows(rows),
            "modes": {mode: summarize_rows([row for row in rows if row["mode"] == mode]) for mode in modes},
            "task_modes": [{"task_id": task, "mode": mode, "statistics": summarize_rows(group)} for (task, mode), group in sorted(task_modes.items())],
            "runs": [{"task_id": task, "mode": mode, "trial": trial, "statistics": summarize_rows(group)} for (task, mode, trial), group in sorted(grouped.items())],
            "matched_baseline": {mode: paired(rows, mode) for mode in modes if mode != "baseline"},
        }
    return result


def main():
    parser = argparse.ArgumentParser(description="Summarize historical agent evaluations without writing files")
    parser.add_argument("--root", type=Path, default=Path.home() / "projects" / "devagent-evaluations")
    args = parser.parse_args()
    try:
        result = summarize(args.root)
    except (ValueError, OSError, csv.Error) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
