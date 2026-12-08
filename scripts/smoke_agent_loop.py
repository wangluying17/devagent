from devagent.config import load_settings
from devagent.providers.deepseek import DeepSeekProvider
from devagent.tools.registry import create_registry
from devagent.runtime.loop import Agent


def main():

    provider = DeepSeekProvider(load_settings())

    registry = create_registry("examples/calculator")

    agent = Agent(
        provider=provider,
        registry=registry,
        max_steps=8,
    )

    task = (
        "First list the supported files in the workspace. "
        "Then inspect the Python source files. "
        "Identify any incorrect arithmetic operations "
        "and explain how to fix them. "
        "Do not modify any files."
    )

    print("=== User Task ===")
    print(task)

    # run the autonomous agent
    answer = agent.run(task)

    print("\n=== Agent Execution ===")
    print("Model rounds:", agent.steps)
    print("Tool calls:", agent.tool_history)

    print("\n=== Final Answer ===")
    print(answer)


if __name__ == "__main__":
    main()
