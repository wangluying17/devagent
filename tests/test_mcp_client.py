import asyncio
import sys

from types import SimpleNamespace

import pytest

from devagent.mcp.client import (
    MCPClient,
    MCPConnection,
    MCPServerConfig,
)


@pytest.fixture
def client(tmp_path):

    # prepare an isolated workspace
    file = tmp_path / "calculator.py"

    file.write_text(
        "def add(a, b):\n    return a - b\n",
        encoding="utf-8",
    )

    config = MCPServerConfig(
        name="filesystem",
        command=sys.executable,
        args=(
            "-m",
            "devagent.mcp.servers.filesystem",
            "--workspace",
            str(tmp_path),
        ),
        timeout_seconds=30,
    )

    return MCPClient(config)


def test_tool_discovery(client):

    async def run():

        async with client.connect() as connection:

            tools = await connection.list_tools()

            names = {tool.name for tool in tools}

            assert names == {
                "list_files",
                "read_file",
            }

            read_tool = next(
                tool
                for tool in tools
                if tool.name == "read_file"
            )

            assert "path" in read_tool.inputSchema[
                "properties"
            ]

            assert "path" in read_tool.inputSchema[
                "required"
            ]

    asyncio.run(run())


def test_tool_execution(client):

    async def run():

        async with client.connect() as connection:

            result = await connection.call_tool(
                "list_files"
            )

            assert not result.isError

            assert result.structuredContent == {
                "files": ["calculator.py"]
            }

            result = await connection.call_tool(
                "read_file",
                {"path": "calculator.py"},
            )

            assert not result.isError

            assert "return a - b" in (
                result.structuredContent["content"]
            )

    asyncio.run(run())


def test_tool_error(client):

    async def run():

        async with client.connect() as connection:

            result = await connection.call_tool(
                "read_file",
                {"path": "../../.env"},
            )

            assert result.isError

            # verify the session remains usable
            result = await connection.call_tool(
                "list_files"
            )

            assert not result.isError

    asyncio.run(run())


class FakeSession:

    def __init__(self, responses):

        self.responses = iter(responses)
        self.cursors = []

    async def list_tools(self, params=None):

        cursor = (
            params.cursor
            if params is not None
            else None
        )

        self.cursors.append(cursor)

        return next(self.responses)


def make_page(names, cursor=None):

    return SimpleNamespace(
        tools=[
            SimpleNamespace(name=name)
            for name in names
        ],
        nextCursor=cursor,
    )


def test_paginated_tool_discovery():

    session = FakeSession([
        make_page(["tool_a"], "page_2"),
        make_page(["tool_b"], "page_3"),
        make_page(["tool_c"]),
    ])

    connection = MCPConnection(
        session=session,
        server_name="fake",
    )

    tools = asyncio.run(
        connection.list_tools()
    )

    assert [tool.name for tool in tools] == [
        "tool_a",
        "tool_b",
        "tool_c",
    ]

    assert session.cursors == [
        None,
        "page_2",
        "page_3",
    ]


def test_repeated_pagination_cursor():

    session = FakeSession([
        make_page(["tool_a"], "page_2"),
        make_page(["tool_b"], "page_2"),
    ])

    connection = MCPConnection(
        session=session,
        server_name="fake",
    )

    with pytest.raises(
        RuntimeError,
        match="Repeated MCP pagination cursor",
    ):

        asyncio.run(
            connection.list_tools()
        )


def test_generic_server_connection(tmp_path):

    # create a different mcp server
    server_file = tmp_path / "math_server.py"

    server_file.write_text(
        "from mcp.server.fastmcp import FastMCP\n"
        "\n"
        "server = FastMCP('math-server')\n"
        "\n"
        "@server.tool()\n"
        "def multiply(a: int, b: int) -> dict[str, int]:\n"
        "    return {'result': a * b}\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    server.run(transport='stdio')\n",
        encoding="utf-8",
    )

    config = MCPServerConfig(
        name="math",
        command=sys.executable,
        args=(str(server_file),),
    )

    client = MCPClient(config)

    async def run():

        async with client.connect() as connection:

            tools = await connection.list_tools()

            assert [tool.name for tool in tools] == [
                "multiply"
            ]

            result = await connection.call_tool(
                "multiply",
                {"a": 6, "b": 7},
            )

            assert not result.isError

            assert result.structuredContent == {
                "result": 42
            }

    asyncio.run(run())
