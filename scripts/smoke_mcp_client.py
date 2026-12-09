import asyncio
import json
import sys

from pathlib import Path

from devagent.mcp.client import MCPClient, MCPServerConfig


async def main():

    workspace = Path("examples/calculator").resolve()

    # configure the filesystem server
    config = MCPServerConfig(
        name="filesystem",
        command=sys.executable,
        args=(
            "-m",
            "devagent.mcp.servers.filesystem",
            "--workspace",
            str(workspace),
        ),
        timeout_seconds=30,
    )

    client = MCPClient(config)

    print("=== Step 1: Connect ===")

    async with client.connect() as connection:

        print("Connected:", connection.server_name)

        # discover all available tools
        print("\n=== Step 2: Discover Tools ===")

        tools = await connection.list_tools()

        for tool in tools:

            print("\nTool:", tool.name)
            print("Description:", tool.description)

            print(json.dumps(
                tool.inputSchema,
                indent=2,
                ensure_ascii=False,
            ))

        assert {tool.name for tool in tools} == {
            "list_files",
            "read_file",
        }

        # execute a discovered tool
        print("\n=== Step 3: List Files ===")

        result = await connection.call_tool(
            "list_files"
        )

        assert not result.isError
        assert result.structuredContent is not None

        print(result.structuredContent)

        assert result.structuredContent["files"] == [
            "calculator.py"
        ]

        # read a workspace file
        print("\n=== Step 4: Read File ===")

        result = await connection.call_tool(
            "read_file",
            {"path": "calculator.py"},
        )

        assert not result.isError
        assert result.structuredContent is not None

        content = result.structuredContent["content"]

        print(content)

        assert "return a - b" in content

        # verify tool errors are preserved
        print("\n=== Step 5: Error Handling ===")

        result = await connection.call_tool(
            "read_file",
            {"path": "missing.py"},
        )

        assert result.isError

        print("PASS: Missing file error preserved")

        result = await connection.call_tool(
            "read_file",
            {"path": "../../.env"},
        )

        assert result.isError

        print("PASS: Path traversal blocked")

    print("\n=== Step 6: Disconnect ===")
    print("Connection context exited")

    print("\nAll MCP client smoke tests passed.")


if __name__ == "__main__":
    asyncio.run(main())
