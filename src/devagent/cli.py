import argparse
import sys

import anyio

from openai import OpenAIError

from devagent.config import load_settings
from devagent.providers.deepseek import DeepSeekProvider
from devagent.tools.registry import create_registry
from devagent.skills.registry import SkillRegistry

from devagent.runtime.harness import (
    resolve_skill,
    build_system_prompt,
    run_local_agent,
    run_mcp_agent,
)


def main(argv: list[str] | None = None) -> int:

    # define the command-line interface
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
        help="Trusted skills directory (default: skills)",
    )

    # prevent conflicting skill options
    skill_group = parser.add_mutually_exclusive_group()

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

    try:

        # list skills without initializing the model
        if args.list_skills:

            if (
                args.task is not None
                or args.workspace is not None
                or args.mcp
            ):
                parser.error(
                    "--list-skills must be used without "
                    "a task, workspace or MCP mode"
                )

            registry = SkillRegistry(
                args.skills_dir
            )

            skills = registry.discover()

            for skill in skills:
                print(
                    f"{skill.name}: {skill.description}"
                )

            return 0

        # validate the execution budget
        if args.max_steps <= 0:
            raise ValueError(
                "max_steps must be greater than zero"
            )

        # determine whether advanced execution is requested
        advanced_mode = (
            args.mcp
            or args.skill is not None
            or args.auto_skill
        )

        # preserve the original cli behavior
        if args.task is None:

            if advanced_mode or args.workspace is not None:
                parser.error(
                    "A task is required for agent execution"
                )

            print("DevAgent is ready.")
            return 0

        if not args.task.strip():
            raise ValueError("Task cannot be empty")

        if args.workspace is None:

            if advanced_mode:
                parser.error(
                    "--workspace is required for MCP "
                    "or skill execution"
                )

            print(f"Task received: {args.task}")
            return 0

        # validate the workspace before calling the model
        local_registry = create_registry(
            args.workspace
        )

        # resolve the optional skill
        skill = resolve_skill(
            task=args.task,
            skills_dir=args.skills_dir,
            skill_name=args.skill,
            auto_skill=args.auto_skill,
        )

        system_prompt = build_system_prompt(skill)

        # report the selected skill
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

        # initialize the model provider
        settings = load_settings()
        provider = DeepSeekProvider(settings)

        # select the tool execution mode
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
            )

        # output the final answer
        print(result.answer)

        # report execution statistics
        print(
            f"\nModel rounds: {result.steps}",
            file=sys.stderr,
        )

        print(
            f"Tool calls: {result.tool_history}",
            file=sys.stderr,
        )

        return 0

    except OpenAIError as error:

        # avoid exposing raw api error details
        print(
            f"Error: Model request failed: "
            f"{type(error).__name__}",
            file=sys.stderr,
        )

        return 1

    except (ValueError, RuntimeError, OSError) as error:

        print(
            f"Error: {error}",
            file=sys.stderr,
        )

        return 1

    except Exception as error:

        # handle unexpected transport and runtime failures
        print(
            f"Error: Execution failed: "
            f"{type(error).__name__}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
