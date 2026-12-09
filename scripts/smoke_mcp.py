import asyncio
import json
import sys

from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():

    # resolve the example workspace
    workspace = Path("examples/calculator").resolve()

    # define the local mcp server process
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "devagent.mcp.servers.filesystem",
            "--workspace",
            str(workspace),
        ],
    )

    print("=== Step 1: Connect to MCP Server ===")

    async with stdio_client(server_params) as (read, write):

        async with ClientSession(read, write) as session:

            # initialize the mcp connection
            await session.initialize()

            print("Connected successfully")

            # discover available tools
            print("\n=== Step 2: Discover Tools ===")

            response = await session.list_tools()

            for tool in response.tools:

                print("\nTool:", tool.name)
                print("Description:", tool.description)

                print(
                    json.dumps(
                        tool.inputSchema,
                        indent=2,
                        ensure_ascii=False,
                    )
                )

            names = {tool.name for tool in response.tools}

            assert names == {"list_files", "read_file"}

            # call the file listing tool
            print("\n=== Step 3: List Files ===")

            result = await session.call_tool(
                "list_files",
                arguments={"path": "."},
            )

            assert not result.isError
            assert result.structuredContent is not None

            print(result.structuredContent)

            assert result.structuredContent["files"] == [
                "calculator.py"
            ]

            # call the file reading tool
            print("\n=== Step 4: Read File ===")

            result = await session.call_tool(
                "read_file",
                arguments={"path": "calculator.py"},
            )

            assert not result.isError
            assert result.structuredContent is not None

            content = result.structuredContent["content"]

            print(content)

            assert "return a - b" in content

            # verify workspace restrictions
            print("\n=== Step 5: Security Check ===")

            result = await session.call_tool(
                "read_file",
                arguments={"path": "../../.env"},
            )

            assert result.isError

            print("PASS: Path traversal blocked")

            print("\nAll MCP smoke tests passed.")


if __name__ == "__main__":
    asyncio.run(main())
