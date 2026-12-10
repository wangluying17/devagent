import asyncio
import sys

from devagent.mcp.client import MCPClient, MCPServerConfig
from devagent.tools.registry import create_registry


def test_local_and_mcp_read_file_descriptions_match(tmp_path):
    local = next(
        schema["function"]["description"]
        for schema in create_registry(tmp_path).schemas()
        if schema["function"]["name"] == "read_file"
    )
    client = MCPClient(MCPServerConfig(
        name="filesystem",
        command=sys.executable,
        args=(
            "-m", "devagent.mcp.servers.filesystem", "--workspace", str(tmp_path),
        ),
    ))

    async def description():
        async with client.connect() as connection:
            tools = await connection.list_tools()
            return next(tool.description for tool in tools if tool.name == "read_file")

    assert asyncio.run(description()) == local
    for requirement in (
        "source analysis", "prefer reading numbered ranges", "start_line and end_line together",
        "start at 1", "include both endpoints", "100 lines", "4000 bytes",
        "Avoid repeatedly reading evidence already obtained",
    ):
        assert requirement in local
