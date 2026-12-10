import argparse
import csv

from pathlib import Path

from eval_agent import (
    complete_usage,
    extract_int,
)


TOKEN_FIELDS = {
    "actual_prompt_tokens": "Actual API prompt tokens",
    "actual_completion_tokens": "Actual API completion tokens",
    "actual_total_tokens": "Actual API total tokens",
}


def recover_file(csv_path):

    with csv_path.open(
        encoding="utf-8",
        newline="",
    ) as stream:

        reader = csv.DictReader(stream)

        fields = list(
            reader.fieldnames or []
        )

        rows = list(reader)

    for field in [
        "api_usage_complete",
        *TOKEN_FIELDS,
    ]:

        if field not in fields:
            fields.append(field)

    recovered = 0

    for row in rows:

        # clear unavailable or previously invalid measurements
        row["api_usage_complete"] = False

        for field in TOKEN_FIELDS:
            row[field] = ""

        # keep failed executions separate
        if row.get("exit_code") != "0":
            continue

        filename = row.get("metrics_file", "")

        if not filename:
            continue

        # restrict metrics lookup to the experiment directory
        if Path(filename).name != filename:
            continue

        metrics_path = csv_path.parent / filename

        if not metrics_path.is_file():
            continue

        text = metrics_path.read_text(
            encoding="utf-8",
            errors="replace",
        )

        if not complete_usage(text):
            continue

        values = {
            field: extract_int(text, label)
            for field, label in TOKEN_FIELDS.items()
        }

        # require all reported token measurements
        if any(
            value is None
            for value in values.values()
        ):
            continue

        row.update(values)

        row["api_usage_complete"] = True

        recovered += 1

    output_path = csv_path.with_name(
        "results_recovered.csv"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:

        writer = csv.DictWriter(
            stream,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Experiment:", csv_path.parent.name)
    print("Total records:", len(rows))
    print("Recovered usage:", recovered)
    print("Output:", output_path)
    print()

    return len(rows), recovered


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=(
            Path.home()
            / "projects"
            / "devagent-evaluations"
        ),
    )

    args = parser.parse_args()

    if not args.root.is_dir():
        parser.error("Evaluation directory does not exist")

    total = 0
    recovered = 0

    for csv_path in sorted(
        args.root.rglob("results.csv")
    ):

        count, valid = recover_file(csv_path)

        total += count
        recovered += valid

    print("=== Recovery Summary ===")
    print("Total records:", total)
    print("Recovered records:", recovered)


if __name__ == "__main__":
    main()
