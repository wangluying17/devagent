"""Run paired coding agent architecture experiments."""

from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path

import json
import os

from devagent.coding.benchmark import (
    BENCHMARK_TASKS,
    evaluate_trial,
)

from devagent.orchestration.benchmark import (
    paired_schedule,
    summarize_comparison,
)

from eval_coding import (
    human_reviewer,
    scripted_reviewer,
    write_csv,
)


def main():

    parser = ArgumentParser(
        description=(
            "Compare single-agent and multi-agent repair"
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
        "--multi-max-model-calls",
        type=int,
        choices=range(1, 17),
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    tasks = [
        task
        for task in BENCHMARK_TASKS
        if args.task is None
        or task.task_id == args.task
    ]

    planned_pairs = (
        len(tasks) * args.trials
    )

    planned_runs = (
        planned_pairs * 2
    )

    multi_limit = (
        args.multi_max_model_calls
        if args.multi_max_model_calls is not None
        else args.max_attempts * 3 + 1
    )

    max_provider_calls = (
        planned_pairs
        * (
            args.max_attempts
            + multi_limit
        )
    )

    output = args.output_dir.expanduser()

    if output.exists():

        parser.error(
            "output directory already exists"
        )

    print(
        "=== Single-Agent vs Multi-Agent Benchmark ==="
    )

    print("Mode:", args.mode)

    print("Proposal format: structured")

    print("Tasks:", len(tasks))

    print("Trials:", args.trials)

    print("Planned pairs:", planned_pairs)

    print("Planned runs:", planned_runs)

    print(
        "Maximum repair attempts:",
        args.max_attempts,
    )

    print(
        "Single-agent call limit:",
        args.max_attempts,
    )

    print(
        "Multi-agent call limit:",
        multi_limit,
    )

    provider_factory = None

    if args.mode == "live":

        print(
            "\nLive evaluation invokes the real model "
            "and may incur API charges."
        )

        print(
            "Maximum provider invocation attempts:",
            max_provider_calls,
        )

        print(
            "Every patch and test execution "
            "requires human approval."
        )

        if input(
            "Start live evaluation? [y/N]: "
        ).strip().lower() != "y":

            print("Evaluation cancelled")

            return 0

        from devagent.cli import (
            DeepSeekProvider,
            load_settings,
        )

        # reuse the same model configuration across arms
        settings = load_settings()

        def provider_factory():

            return DeepSeekProvider(
                settings
            )

        reviewer = human_reviewer

    else:

        print(
            "Scripted evaluation uses reference "
            "responses and never invokes a live model."
        )

        reviewer = scripted_reviewer

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    records = []

    interrupted = False
    harness_failed = False

    with (
        output / "results.jsonl"
    ).open(
        "x",
        encoding="utf-8",
    ) as file:

        try:

            for task, trial, strategy in paired_schedule(
                tasks,
                args.trials,
            ):

                print(
                    f"\n=== {task.task_id} "
                    f"/ trial {trial} "
                    f"/ {strategy} ==="
                )

                record = evaluate_trial(
                    task,
                    trial=trial,
                    mode=args.mode,
                    reviewer=reviewer,
                    max_attempts=(
                        args.max_attempts
                    ),
                    proposal_format="structured",
                    strategy=strategy,
                    provider_factory=(
                        provider_factory
                    ),
                    multi_max_model_calls=(
                        multi_limit
                        if strategy == "multi"
                        else None
                    ),
                )

                records.append(record)

                file.write(
                    json.dumps(
                        asdict(record),
                        ensure_ascii=False,
                        allow_nan=False,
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
                    "Holdout verified:",
                    record.verified,
                )

                print(
                    "Repair attempts:",
                    record.model_attempts,
                )

                print(
                    "API call attempts:",
                    record.api_call_attempts,
                )

                print(
                    "Actual API tokens:",
                    record.actual_api_total_tokens,
                )

                print(
                    "Reviewer rejections:",
                    record.review_rejections,
                )

                print(
                    "Budget denials:",
                    record.budget_denials,
                )

                if record.status == "harness_error":

                    print(
                        "Harness error:",
                        record.diagnostic,
                    )

                    harness_failed = True

                    break

        except KeyboardInterrupt:

            interrupted = True

            print(
                "\nEvaluation interrupted. "
                "Completed records will be preserved."
            )

    write_csv(
        output / "results.csv",
        records,
    )

    summary = summarize_comparison(
        records
    )

    summary.update(
        {
            "mode": args.mode,

            "proposal_format": "structured",

            "provider_backend": (
                "direct"
                if args.mode == "live"
                else "reference"
            ),

            "planned_pairs": planned_pairs,

            "planned_runs": planned_runs,

            "completed_runs": len(records),

            "complete_experiment": (
                len(records) == planned_runs
                and not interrupted
                and not harness_failed
            ),

            "task_ids": [
                task.task_id
                for task in tasks
            ],

            "trials": args.trials,

            "max_attempts": (
                args.max_attempts
            ),

            "single_call_limit": (
                args.max_attempts
            ),

            "multi_call_limit": multi_limit,

            "planned_max_provider_calls": (
                max_provider_calls
                if args.mode == "live"
                else 0
            ),
        }
    )

    summary_text = (
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )

    (
        output / "summary.json"
    ).write_text(
        summary_text,
        encoding="utf-8",
    )

    print(
        "\n=== Comparison Summary ==="
    )

    print(summary_text)

    print(
        "Results directory:",
        output,
    )

    if interrupted:

        return 130

    if harness_failed:

        return 1

    if args.mode == "scripted":

        return (
            0
            if all(
                record.verified
                for record in records
            )
            else 1
        )

    return 0


if __name__ == "__main__":

    raise SystemExit(main())