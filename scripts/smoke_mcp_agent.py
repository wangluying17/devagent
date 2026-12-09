import sys

from pathlib import Path

import anyio
from anyio import to_thread

from devagent.config import load_settings
from devagent.providers.deepseek import DeepSeekProvider
from devagent.runtime.loop import Agent
from devagent.tools.registry import ToolRegistry

from devagent.mcp.client import (
    MCPClient,
    MCPServerConfig,
)

from devagent.mcp.adapter import UnifiedToolRegistry


async def main():

    workspace = Path("examples/calculator").resolve()

    provider = DeepSeekProvider(load_settings())

    config = MCPServerConfig(
        name="filesystem",
        command=sys.executable,
        args=(
            "-m",
            "devagent.mcp.servers.filesystem",
            "--workspace",
            str(workspace),
        ),
    )

    client = MCPClient(config)

    # use an empty local registry for this smoke test
    local_registry = ToolRegistry()

    registry = UnifiedToolRegistry(local_registry)

    print("=== Step 1: Connect MCP Server ===")

    async with client.connect() as connection:

        # discover and register approved mcp tools
        await registry.add_connection(
            connection,
            allowed_tools={
                "list_files",
                "read_file",
            },
        )

        print("\n=== Step 2: Available Tools ===")

        for schema in registry.schemas():
            print(schema["function"]["name"])

        agent = Agent(
            provider=provider,
            registry=registry,
            max_steps=8,
        )

        task = (
            "First use the available MCP tool to list files. "
            "Then read the Python source files using MCP. "
            "Identify incorrect arithmetic operations "
            "and explain how to fix them. "
            "Do not modify any files."
        )

        print("\n=== Step 3: Run Agent ===")

        # execute the synchronous agent in a worker thread
        answer = await to_thread.run_sync(
            agent.run,
            task,
        )

        print("\n=== Execution Statistics ===")
        print("Model rounds:", agent.steps)
        print("Tool calls:", agent.tool_history)

        print("\n=== Final Answer ===")
        print(answer)

        assert (
            "mcp__filesystem__list_files"
            in agent.tool_history
        )

        assert (
            "mcp__filesystem__read_file"
            in agent.tool_history
        )

    print("\nMCP connection closed.")


if __name__ == "__main__":
    anyio.run(main)
