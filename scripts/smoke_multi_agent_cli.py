"""Interactive multi-agent CLI smoke test using an isolated synthetic task."""

import argparse
import ast
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from devagent.coding.benchmark import BENCHMARK_TASKS
from devagent.coding.repair_cli import main as repair_main
from devagent.orchestration.benchmark import ReferenceMultiRoleProvider


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit a JSON repair summary")
    parser.add_argument("--live", action="store_true", help="use the configured model provider")
    parser.add_argument("--max-attempts", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--max-model-calls", type=int, choices=range(1, 17), default=4)
    args = parser.parse_args(argv)

    task = next(item for item in BENCHMARK_TASKS if item.task_id == "addition")

    def provider_factory():
        if args.live:
            from devagent.config import load_settings
            from devagent.providers.deepseek import DeepSeekProvider

            return DeepSeekProvider(load_settings())
        return ReferenceMultiRoleProvider(task)

    with TemporaryDirectory(prefix="devagent-multi-cli-") as directory:
        workspace = Path(directory)
        source = workspace / "solution.py"
        tests = workspace / "test_public.py"
        source.write_text(task.buggy_source, encoding="utf-8")
        tests.write_text(task.public_tests, encoding="utf-8")

        arguments = [
            task.description,
            "--workspace", str(workspace),
            "--editable", "solution.py",
            "--strategy", "multi",
            "--max-attempts", str(args.max_attempts),
            "--max-model-calls", str(args.max_model_calls),
        ]
        if args.json:
            arguments.append("--json")

        print("Synthetic workspace:", workspace, file=sys.stderr)
        print("Each patch and test execution requires your approval.", file=sys.stderr)
        result = repair_main(arguments, provider_factory=provider_factory)
        if result != 0:
            return result

        updated = source.read_text(encoding="utf-8")
        try:
            ast.parse(updated)
        except SyntaxError:
            print("Repair produced invalid Python source.", file=sys.stderr)
            return 1
        if updated == task.buggy_source or tests.read_text(encoding="utf-8") != task.public_tests:
            print("Source or test verification failed.", file=sys.stderr)
            return 1
        if not args.live and updated != task.reference_source:
            print("Source differs from the synthetic reference.", file=sys.stderr)
            return 1

        print("Verified repaired source; temporary workspace will be removed.", file=sys.stderr)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
