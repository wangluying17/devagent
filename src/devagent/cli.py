import argparse
import sys

from openai import OpenAIError

from devagent.config import load_settings
from devagent.providers.deepseek import DeepSeekProvider
from devagent.runtime.loop import Agent
from devagent.tools.registry import create_registry


def main(argv: list[str] | None = None) -> int:

    # define command-line arguments
    parser = argparse.ArgumentParser(
        prog="devagent",
        description="An extensible agent runtime for autonomous task execution.",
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
        help="Path to the agent workspace",
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=8,
        help="Maximum number of model rounds (default: 8)",
    )

    args = parser.parse_args(argv)

    # preserve the original cli behavior
    if args.task is None:
        print("DevAgent is ready.")
        return 0

    if not args.task.strip():
        print("Error: Task cannot be empty", file=sys.stderr)
        return 1

    if args.max_steps <= 0:
        print(
            "Error: max_steps must be greater than zero",
            file=sys.stderr,
        )
        return 1

    if args.workspace is None:
        print(f"Task received: {args.task}")
        return 0

    try:

        # initialize the tool registry
        registry = create_registry(args.workspace)

        # initialize the model provider
        settings = load_settings()
        provider = DeepSeekProvider(settings)

        # initialize the agent runtime
        agent = Agent(
            provider=provider,
            registry=registry,
            max_steps=args.max_steps,
        )

        # execute the user task
        answer = agent.run(args.task)

        # return the final answer
        print(answer)

        # report execution statistics
        print(
            f"\nModel rounds: {agent.steps}",
            file=sys.stderr,
        )

        print(
            f"Tool calls: {agent.tool_history}",
            file=sys.stderr,
        )

        return 0

    except (ValueError, RuntimeError, OSError, OpenAIError) as error:

        print(
            f"Error: {error}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
