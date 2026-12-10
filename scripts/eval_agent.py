import argparse
import ast
import csv
import re
import subprocess
import sys
import tempfile

from pathlib import Path
from time import perf_counter


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CASES = [
    {
        "id": "calculator",
        "workspace": "examples/calculator",
        "skill": "code-reviewer",
        "task": (
            "Review the calculator source code and "
            "identify incorrect arithmetic operations. "
            "Explain the evidence and recommended fix. "
            "Do not modify files."
        ),
    },
    {
        "id": "runtime",
        "workspace": "src/devagent",
        "skill": None,
        "task": (
            "Explain how DevAgent limits model execution "
            "rounds. Cite relevant file paths and line "
            "numbers."
        ),
    },
    {
        "id": "career",
        "workspace": "examples/career",
        "skill": "job-matcher",
        "task": (
            "分析简历与JD的岗位匹配程度，"
            "列出匹配项、缺失项和证据。"
            "不得编造候选人经历。"
        ),
    },
]


MODE_OPTIONS = {
    "baseline": [],
    "budget-only": [
        "--token-budget", "12000",
    ],
    "bm25": [
        "--retrieval", "bm25",
        "--token-budget", "12000",
    ],
    "hybrid": [
        "--retrieval", "hybrid",
        "--token-budget", "12000",
    ],
}


def extract_int(text, label):

    match = re.search(
        rf"^{re.escape(label)}:\s*(\d+)\s*$",
        text,
        flags=re.MULTILINE,
    )

    if match is None:
        return None

    return int(match.group(1))


def extract_tool_count(text):

    match = re.search(
        r"^Tool calls:\s*(.+)$",
        text,
        flags=re.MULTILINE,
    )

    if match is None:
        return None

    try:

        calls = ast.literal_eval(
            match.group(1)
        )

    except (ValueError, SyntaxError):

        return None

    if not isinstance(calls, list):
        return None

    return len(calls)


def complete_usage(text):

    match = re.search(
        r"^API usage coverage:[ \t]*(\d+)/(\d+)(?:[ \t]+rounds)?[ \t]*$",
        text,
        flags=re.MULTILINE,
    )

    if match is None:
        return False

    measured, total = map(
        int,
        match.groups(),
    )

    return measured == total and total > 0


def extract_failure_types(text):

    matches = re.findall(
        r"^Failure type:[ \t]*([A-Za-z_][A-Za-z0-9_]*)[ \t]*$",
        text,
        flags=re.MULTILINE,
    )
    return ", ".join(dict.fromkeys(matches))


def extract_partial_coverage(text):

    match = re.search(
        r"^Partial API usage coverage:[ \t]*(\d+)/(\d+)(?:[ \t]+rounds)?[ \t]*$",
        text,
        flags=re.MULTILINE,
    )
    return "/".join(match.groups()) if match else ""


def run_case(case, mode, trial, output_dir):

    command = [
        sys.executable,
        "-m",
        "devagent.cli",
        case["task"],
        "--workspace",
        case["workspace"],
        "--max-steps",
        "8",
        "--mcp",
        *MODE_OPTIONS[mode],
    ]

    if case["skill"] is not None:

        command.extend([
            "--skill",
            case["skill"],
        ])

    print(
        f"\nRunning: {case['id']} | "
        f"{mode} | Trial {trial}",
        flush=True,
    )

    start = perf_counter()

    try:

        process = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
            check=False,
        )

        stdout = process.stdout
        stderr = process.stderr
        return_code = process.returncode

    except subprocess.TimeoutExpired as error:

        stdout = error.stdout or ""
        stderr = error.stderr or ""

        if isinstance(stdout, bytes):
            stdout = stdout.decode(
                "utf-8", errors="replace"
            )

        if isinstance(stderr, bytes):
            stderr = stderr.decode(
                "utf-8", errors="replace"
            )

        stderr += "\nBenchmark timeout."
        return_code = 124

    elapsed = perf_counter() - start

    prefix = (
        f"{case['id']}_{mode}_{trial}"
    )

    answer_path = (
        output_dir / f"{prefix}_answer.txt"
    )

    metrics_path = (
        output_dir / f"{prefix}_metrics.txt"
    )

    # store raw evidence for manual task evaluation
    answer_path.write_text(
        stdout,
        encoding="utf-8",
    )

    metrics_path.write_text(
        stderr,
        encoding="utf-8",
    )

    usage_complete = (
        return_code == 0
        and complete_usage(stderr)
    )

    row = {
        "task_id": case["id"],
        "mode": mode,
        "trial": trial,
        "exit_code": return_code,
        "latency_seconds": round(elapsed, 3),
        "model_rounds": extract_int(
            stderr,
            "Model rounds",
        ),
        "tool_calls": extract_tool_count(
            stderr
        ),
        "estimated_input_tokens": extract_int(
            stderr,
            "Cumulative estimated model input",
        ),
        "estimated_history_saved": extract_int(
            stderr,
            "Estimated history tokens saved",
        ),
        "api_usage_complete": usage_complete,
        "actual_prompt_tokens": None,
        "actual_completion_tokens": None,
        "actual_total_tokens": None,
        "task_success": "",
        "answer_file": answer_path.name,
        "metrics_file": metrics_path.name,
        "failure_type": "",
        "partial_attempted_rounds": None,
        "partial_completed_rounds": None,
        "partial_tool_calls": None,
        "partial_estimated_input_tokens": None,
        "partial_api_usage_coverage": "",
        "partial_prompt_tokens": None,
        "partial_completion_tokens": None,
        "partial_total_tokens": None,
    }

    # report actual usage only when coverage is complete
    if usage_complete:

        row["actual_prompt_tokens"] = extract_int(
            stderr,
            "Actual API prompt tokens",
        )

        row["actual_completion_tokens"] = extract_int(
            stderr,
            "Actual API completion tokens",
        )

        row["actual_total_tokens"] = extract_int(
            stderr,
            "Actual API total tokens",
        )

    if return_code != 0:

        row["failure_type"] = extract_failure_types(stderr)
        row["partial_api_usage_coverage"] = extract_partial_coverage(stderr)
        labels = {
            "partial_attempted_rounds": "Partial attempted model rounds",
            "partial_completed_rounds": "Partial completed model rounds",
            "partial_tool_calls": "Partial completed tool calls",
            "partial_estimated_input_tokens": "Partial estimated input tokens",
            "partial_prompt_tokens": "Partial API prompt tokens",
            "partial_completion_tokens": "Partial API completion tokens",
            "partial_total_tokens": "Partial API total tokens",
        }
        for field, label in labels.items():
            row[field] = extract_int(stderr, label)

    print(
        "Exit code:", return_code,
        "| Rounds:", row["model_rounds"],
        "| Tool calls:", row["tool_calls"],
        "| Prompt tokens:", row["actual_prompt_tokens"],
        "| Latency:", row["latency_seconds"],
    )

    return row


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(MODE_OPTIONS),
        default=["baseline", "hybrid"],
    )

    args = parser.parse_args()

    if not 1 <= args.repeats <= 5:

        parser.error(
            "--repeats must be between 1 and 5"
        )

    modes = list(dict.fromkeys(args.modes))

    # keep benchmark outputs outside the source repository
    parent = (
        Path.home()
        / "projects"
        / "devagent-evaluations"
    )

    parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_dir = Path(
        tempfile.mkdtemp(
            prefix="agent-",
            dir=parent,
        )
    )

    results_path = output_dir / "results.csv"

    print("=== DevAgent End-to-End Evaluation ===")

    print(
        "Planned runs:",
        len(CASES) * len(modes) * args.repeats,
    )

    print("Output directory:", output_dir)

    writer = None
    completed = 0

    with results_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:

        for trial in range(
            1,
            args.repeats + 1,
        ):

            # alternate execution order between trials
            ordered_modes = (
                modes
                if trial % 2 == 1
                else list(reversed(modes))
            )

            for case in CASES:

                for mode in ordered_modes:

                    row = run_case(
                        case,
                        mode,
                        trial,
                        output_dir,
                    )

                    if writer is None:

                        writer = csv.DictWriter(
                            stream,
                            fieldnames=list(row),
                        )

                        writer.writeheader()

                    writer.writerow(row)
                    stream.flush()

                    completed += 1

    print("\n=== Evaluation Complete ===")

    print("Completed runs:", completed)
    print("Results:", results_path)

    print(
        "Review the answer files and manually label "
        "task_success before comparing task quality."
    )


if __name__ == "__main__":

    main()
