import argparse
import sys

import anyio

from openai import OpenAIError

from devagent.config import load_settings
from devagent.providers.deepseek import DeepSeekProvider
from devagent.tools.registry import create_registry
from devagent.skills.registry import SkillRegistry

from devagent.context.engine import (
    create_context_engine,
)

from devagent.runtime.harness import (
    ExecutionResult,
    resolve_skill,
    build_system_prompt,
    run_local_agent,
    run_mcp_agent,
)


def print_metrics(
    result: ExecutionResult,
) -> None:

    info = result.context_info

    if info is not None:

        print(
            f"Retrieval mode: {info.mode}",
            file=sys.stderr,
        )

        print(
            f"Indexed files: {info.indexed_files}",
            file=sys.stderr,
        )

        print(
            f"Indexed chunks: {info.indexed_chunks}",
            file=sys.stderr,
        )

        print(
            f"Index issues: {info.index_issues}",
            file=sys.stderr,
        )

        print(
            f"Index truncated: {info.index_truncated}",
            file=sys.stderr,
        )

        print(
            f"Retrieved chunks: {info.retrieved_chunks}",
            file=sys.stderr,
        )

        print(
            f"Selected chunks: {info.selected_chunks}",
            file=sys.stderr,
        )

        print(
            f"Initial estimated input tokens: "
            f"{info.initial_input_tokens}",
            file=sys.stderr,
        )

    else:

        print(
            "Context engine: disabled",
            file=sys.stderr,
        )

    metrics = result.round_metrics

    if not metrics:
        return

    print(
        "\n=== Model Round Metrics ===",
        file=sys.stderr,
    )

    for item in metrics:

        print(
            f"Round {item.round_number}: "
            f"estimated input "
            f"{item.estimated_raw_tokens} "
            f"-> {item.estimated_input_tokens}, "
            f"compacted results="
            f"{item.compacted_results}",
            file=sys.stderr,
        )

        if item.usage is not None:

            print(
                f"  API usage: "
                f"prompt={item.usage.prompt_tokens}, "
                f"completion="
                f"{item.usage.completion_tokens}, "
                f"total={item.usage.total_tokens}",
                file=sys.stderr,
            )

    estimated_raw = sum(
        item.estimated_raw_tokens
        for item in metrics
    )

    estimated_input = sum(
        item.estimated_input_tokens
        for item in metrics
    )

    print(
        f"\nCumulative estimated raw input: "
        f"{estimated_raw}",
        file=sys.stderr,
    )

    print(
        f"Cumulative estimated model input: "
        f"{estimated_input}",
        file=sys.stderr,
    )

    print(
        f"Estimated history tokens saved: "
        f"{estimated_raw - estimated_input}",
        file=sys.stderr,
    )

    usages = [
        item.usage
        for item in metrics
        if item.usage is not None
    ]

    print(
        f"API usage coverage: "
        f"{len(usages)}/{len(metrics)} rounds",
        file=sys.stderr,
    )

    if not usages:

        print(
            "Actual API usage: unavailable",
            file=sys.stderr,
        )

        return

    if len(usages) != len(metrics):

        print(
            "Warning: API usage is incomplete; "
            "the following totals are partial.",
            file=sys.stderr,
        )

    print(
        f"Actual API prompt tokens: "
        f"{sum(item.prompt_tokens for item in usages)}",
        file=sys.stderr,
    )

    print(
        f"Actual API completion tokens: "
        f"{sum(item.completion_tokens for item in usages)}",
        file=sys.stderr,
    )

    print(
        f"Actual API total tokens: "
        f"{sum(item.total_tokens for item in usages)}",
        file=sys.stderr,
    )


def main(
    argv: list[str] | None = None,
) -> int:

    parser = argparse.ArgumentParser(
        prog="devagent",
        description=(
            "An extensible agent runtime "
            "for autonomous task execution."
        ),
    )

    parser.add_argument(
        "task",
        nargs="?",
        help="Task to execute",
    )

    parser.add_argument(
        "--workspace",
        type=str,
        default=None,
        help="Allowed workspace directory",
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=8,
        help="Maximum model rounds (default: 8)",
    )

    parser.add_argument(
        "--mcp",
        action="store_true",
        help="Use MCP filesystem tools",
    )

    parser.add_argument(
        "--skills-dir",
        type=str,
        default="skills",
        help="Trusted skills directory",
    )

    parser.add_argument(
        "--retrieval",
        choices=[
            "none",
            "bm25",
            "embedding",
            "hybrid",
        ],
        default="none",
        help="Workspace retrieval mode",
    )

    parser.add_argument(
        "--token-budget",
        type=int,
        default=None,
        help=(
            "Estimated total token budget; "
            "includes 2048 reserved output tokens"
        ),
    )

    skill_group = (
        parser.add_mutually_exclusive_group()
    )

    skill_group.add_argument(
        "--skill",
        type=str,
        default=None,
        help="Activate a specific skill",
    )

    skill_group.add_argument(
        "--auto-skill",
        action="store_true",
        help="Automatically select a relevant skill",
    )

    skill_group.add_argument(
        "--list-skills",
        action="store_true",
        help="List available skills",
    )

    args = parser.parse_args(argv)

    context_enabled = (
        args.retrieval != "none"
        or args.token_budget is not None
    )

    try:

        if args.list_skills:

            if (
                args.task is not None
                or args.workspace is not None
                or args.mcp
                or context_enabled
            ):

                parser.error(
                    "--list-skills must be used "
                    "without execution options"
                )

            registry = SkillRegistry(
                args.skills_dir
            )

            for skill in registry.discover():

                print(
                    f"{skill.name}: "
                    f"{skill.description}"
                )

            return 0

        if args.max_steps <= 0:

            raise ValueError(
                "max_steps must be greater than zero"
            )

        advanced_mode = (
            args.mcp
            or args.skill is not None
            or args.auto_skill
            or context_enabled
        )

        if args.task is None:

            if (
                advanced_mode
                or args.workspace is not None
            ):

                parser.error(
                    "A task is required for agent execution"
                )

            print("DevAgent is ready.")

            return 0

        if not args.task.strip():

            raise ValueError(
                "Task cannot be empty"
            )

        if args.workspace is None:

            if advanced_mode:

                parser.error(
                    "--workspace is required for "
                    "MCP, skill or context execution"
                )

            print(f"Task received: {args.task}")

            return 0

        # validate the workspace and configure local tools
        local_registry = create_registry(
            args.workspace
        )

        skill = resolve_skill(
            task=args.task,
            skills_dir=args.skills_dir,
            skill_name=args.skill,
            auto_skill=args.auto_skill,
        )

        system_prompt = build_system_prompt(
            skill
        )

        if skill is not None:

            print(
                f"Skill: {skill.metadata.name}",
                file=sys.stderr,
            )

        elif args.auto_skill:

            print(
                "Skill: none (no unique match)",
                file=sys.stderr,
            )

        # configure retrieval and context management
        context_engine = create_context_engine(
            workspace=args.workspace,
            mode=args.retrieval,
            token_budget=args.token_budget,
        )

        settings = load_settings()

        provider = DeepSeekProvider(
            settings
        )

        if args.mcp:

            print(
                "Tool mode: mcp",
                file=sys.stderr,
            )

            result = anyio.run(
                run_mcp_agent,
                provider,
                args.workspace,
                args.task,
                args.max_steps,
                system_prompt,
                context_engine,
            )

        else:

            print(
                "Tool mode: local",
                file=sys.stderr,
            )

            result = run_local_agent(
                provider=provider,
                registry=local_registry,
                task=args.task,
                max_steps=args.max_steps,
                system_prompt=system_prompt,
                context_engine=context_engine,
            )

        # keep the answer separate from runtime diagnostics
        print(result.answer)

        print(
            f"\nModel rounds: {result.steps}",
            file=sys.stderr,
        )

        print(
            f"Tool calls: {result.tool_history}",
            file=sys.stderr,
        )

        print_metrics(result)

        return 0

    except OpenAIError as error:

        print(
            f"Error: Model request failed: "
            f"{type(error).__name__}",
            file=sys.stderr,
        )

        return 1

    except (
        ValueError,
        RuntimeError,
        OSError,
    ) as error:

        print(
            f"Error: {error}",
            file=sys.stderr,
        )

        return 1

    except Exception as error:

        print(
            f"Error: Execution failed: "
            f"{type(error).__name__}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())
