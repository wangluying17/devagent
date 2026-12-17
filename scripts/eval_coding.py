"""Run coding agent benchmarks with isolated workspaces."""

from argparse import ArgumentParser
from dataclasses import asdict, fields
from pathlib import Path

import csv
import json
import os

from devagent.coding.approved_actions import (
    PatchApproval,
    TestApproval,
)
from devagent.coding.benchmark import (
    BENCHMARK_TASKS,
    TrialRecord,
    evaluate_trial,
    summarize,
)


def human_reviewer(plan):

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

    if isinstance(plan, PatchApproval):

        print("\nProposed patch:")
        print(plan.diff)

    elif isinstance(plan, TestApproval):

        print("Command: pytest")

        print(
            "Timeout:",
            plan.timeout_seconds,
        )

        print(
            "Memory:",
            plan.memory_mb,
        )

        print(
            "Source digest:",
            plan.source_digest,
        )

    answer = input(
        "Approve this operation? [y/N]: "
    ).strip().lower()

    return answer == "y"


def scripted_reviewer(plan):
    """Approve deterministic reference fixture operations."""

    print(
        "Scripted fixture approval:",
        plan.request.action.value,
    )

    return True


def write_csv(
    path,
    records,
):

    names = [
        item.name
        for item in fields(TrialRecord)
    ]

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=names,
        )

        writer.writeheader()

        for record in records:

            writer.writerow(
                asdict(record)
            )


def main():

    parser = ArgumentParser(
        description=(
            "Evaluate bounded coding agent repair"
        )
    )

    parser.add_argument(
        "--mode",
        required=True,
        choices=[
            "scripted",
            "live",
        ],
    )

    parser.add_argument(
        "--task",
        choices=[
            task.task_id
            for task in BENCHMARK_TASKS
        ],
    )

    parser.add_argument(
        "--proposal-format",
        choices=["diff", "structured"],
        default="diff",
    )

    parser.add_argument(
        "--trials",
        type=int,
        choices=range(1, 6),
        default=1,
    )

    parser.add_argument(
        "--max-attempts",
        type=int,
        choices=range(1, 6),
        default=3,
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )

    arguments = parser.parse_args()

    tasks = [
        task
        for task in BENCHMARK_TASKS
        if arguments.task is None
        or task.task_id == arguments.task
    ]

    planned_runs = (
        len(tasks) * arguments.trials
    )

    print("=== Coding Agent Benchmark ===")

    print(
        "Mode:",
        arguments.mode,
    )

    print("Proposal format:", arguments.proposal_format)

    print(
        "Tasks:",
        len(tasks),
    )

    print(
        "Trials:",
        arguments.trials,
    )

    print(
        "Planned runs:",
        planned_runs,
    )

    print(
        "Maximum repair attempts:",
        arguments.max_attempts,
    )

    if arguments.mode == "live":

        print(
            "\nLive mode invokes the configured "
            "model API and may incur charges."
        )

        print(
            "Maximum proposal calls:",
            planned_runs
            * arguments.max_attempts,
        )

        answer = input(
            "Start live evaluation? [y/N]: "
        ).strip().lower()

        if answer != "y":

            print("Evaluation cancelled")

            return 0

        reviewer = human_reviewer

    else:

        print(
            "Scripted mode uses reference solutions. "
            "These results are not model performance."
        )

        reviewer = scripted_reviewer

    output = arguments.output_dir.expanduser()

    # never overwrite a previous experiment
    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    records = []

    results_path = (
        output / "results.jsonl"
    )

    with results_path.open(
        "x",
        encoding="utf-8",
    ) as file:

        for task in tasks:

            for trial in range(
                1,
                arguments.trials + 1,
            ):

                print(
                    f"\n=== {task.task_id} "
                    f"trial {trial} ==="
                )

                record = evaluate_trial(
                    task,
                    trial=trial,
                    mode=arguments.mode,
                    proposal_format=arguments.proposal_format,
                    reviewer=reviewer,
                    max_attempts=(
                        arguments.max_attempts
                    ),
                )

                records.append(record)

                file.write(
                    json.dumps(
                        asdict(record),
                        ensure_ascii=False,
                    )
                    + "\n"
                )

                file.flush()

                os.fsync(
                    file.fileno()
                )

                print(
                    "Status:",
                    record.status,
                )

                print(
                    "Public verified:",
                    record.public_verified,
                )

                print(
                    "Verified:",
                    record.verified,
                )

                print(
                    "Model attempts:",
                    record.model_attempts,
                )

                print(
                    "Actual API tokens:",
                    record.actual_api_total_tokens,
                )

    write_csv(
        output / "results.csv",
        records,
    )

    summary = summarize(records)

    summary.update(
        {
            "mode": arguments.mode,
            "proposal_format": arguments.proposal_format,

            "planned_runs": planned_runs,

            "completed_runs": len(records),

            "task_ids": [
                task.task_id
                for task in tasks
            ],

            "trials": arguments.trials,

            "max_attempts": (
                arguments.max_attempts
            ),
        }
    )

    (output / "summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print("\n=== Benchmark Summary ===")

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(
        "\nResults directory:",
        output,
    )

    if arguments.mode == "scripted":

        return (
            0
            if all(
                record.verified
                for record in records
            )
            else 1
        )

    # individual model failures remain evaluation results
    return (
        1
        if any(
            record.status == "harness_error"
            for record in records
        )
        else 0
    )


if __name__ == "__main__":

    raise SystemExit(main())
