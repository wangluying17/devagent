import json
import sys

import anyio
import pytest

from anyio import to_thread
from mcp.types import Tool, TextContent, CallToolResult

from devagent.runtime.loop import Agent

from devagent.tools.registry import (
    ToolRegistry,
    create_registry,
)

from devagent.mcp.client import (
    MCPClient,
    MCPServerConfig,
)

from devagent.mcp.adapter import UnifiedToolRegistry


class FakeConnection:

    def __init__(self, name, result=None):

        self.server_name = name
        self.calls = []

        self.result = result or CallToolResult(
            content=[],
            structuredContent={"value": 42},
        )

    async def list_tools(self):

        return [
            Tool(
                name="read_file",
                description="Read a file",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                        },
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            ),
        ]

    async def call_tool(self, name, arguments):

        self.calls.append((name, arguments))

        return self.result


def make_response(name, arguments, call_id):

    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments),
                },
            },
        ],
    }


def test_namespaced_tool_discovery():

    async def run():

        registry = UnifiedToolRegistry(
            ToolRegistry()
        )

        first = FakeConnection("filesystem")
        second = FakeConnection("github")

        await registry.add_connection(
            first,
            {"read_file"},
        )

        await registry.add_connection(
            second,
            {"read_file"},
        )

        schemas = registry.schemas()

        names = {
            schema["function"]["name"]
            for schema in schemas
        }

        assert names == {
            "mcp__filesystem__read_file",
            "mcp__github__read_file",
        }

        result = await to_thread.run_sync(
            registry.execute,
            "mcp__github__read_file",
            '{"path": "example.py"}',
        )

        assert json.loads(result)["ok"] is True

        assert first.calls == []

        assert second.calls == [
            ("read_file", {"path": "example.py"})
        ]

    anyio.run(run)


def test_duplicate_tool_rejected():

    async def run():

        registry = UnifiedToolRegistry(
            ToolRegistry()
        )

        connection = FakeConnection("filesystem")

        await registry.add_connection(
            connection,
            {"read_file"},
        )

        with pytest.raises(
            ValueError,
            match="Tool name collision",
        ):
            await registry.add_connection(
                connection,
                {"read_file"},
            )

    anyio.run(run)


@pytest.mark.parametrize(
    "arguments",
    [
        "{}",
        '{"path": 123}',
        '["calculator.py"]',
        "not json",
    ],
)
def test_invalid_mcp_arguments(arguments):

    async def run():

        registry = UnifiedToolRegistry(
            ToolRegistry()
        )

        connection = FakeConnection("filesystem")

        await registry.add_connection(
            connection,
            {"read_file"},
        )

        result = await to_thread.run_sync(
            registry.execute,
            "mcp__filesystem__read_file",
            arguments,
        )

        assert json.loads(result) == {
            "ok": False,
            "error": "Invalid tool arguments",
        }

        # ensure invalid requests never reach the server
        assert connection.calls == []

    anyio.run(run)


def test_tool_allowlist():

    async def run():

        registry = UnifiedToolRegistry(
            ToolRegistry()
        )

        connection = FakeConnection("filesystem")

        # do not authorize any remote tools
        await registry.add_connection(
            connection,
            set(),
        )

        assert registry.schemas() == []

        result = await to_thread.run_sync(
            registry.execute,
            "mcp__filesystem__read_file",
            '{"path": "calculator.py"}',
        )

        assert json.loads(result)["ok"] is False
        assert connection.calls == []

    anyio.run(run)


def test_mcp_error_normalization():

    async def run():

        connection = FakeConnection(
            "filesystem",
            result=CallToolResult(
                isError=True,
                content=[
                    TextContent(
                        type="text",
                        text="File does not exist",
                    ),
                ],
            ),
        )

        registry = UnifiedToolRegistry(
            ToolRegistry()
        )

        await registry.add_connection(
            connection,
            {"read_file"},
        )

        result = await to_thread.run_sync(
            registry.execute,
            "mcp__filesystem__read_file",
            '{"path": "missing.py"}',
        )

        assert json.loads(result) == {
            "ok": False,
            "error": "File does not exist",
        }

    anyio.run(run)


def test_text_result_normalization():

    async def run():

        connection = FakeConnection(
            "filesystem",
            result=CallToolResult(
                content=[
                    TextContent(
                        type="text",
                        text="Example content",
                    ),
                ],
            ),
        )

        registry = UnifiedToolRegistry(
            ToolRegistry()
        )

        await registry.add_connection(
            connection,
            {"read_file"},
        )

        result = await to_thread.run_sync(
            registry.execute,
            "mcp__filesystem__read_file",
            '{"path": "example.py"}',
        )

        assert json.loads(result) == {
            "ok": True,
            "data": "Example content",
        }

    anyio.run(run)


def test_agent_with_local_and_mcp_tools(tmp_path):

    # prepare a real workspace
    file = tmp_path / "calculator.py"

    file.write_text(
        "def add(a, b):\n    return a - b\n",
        encoding="utf-8",
    )

    class FakeProvider:

        def __init__(self):
            self.rounds = 0

        def complete(self, messages, tools=None, tool_choice=None):

            self.rounds += 1

            if self.rounds == 1:

                return make_response(
                    "list_files",
                    {},
                    "call_1",
                )

            if self.rounds == 2:

                result = json.loads(
                    messages[-1]["content"]
                )

                assert result["data"] == [
                    "calculator.py"
                ]

                return make_response(
                    "mcp__filesystem__read_file",
                    {"path": "calculator.py"},
                    "call_2",
                )

            result = json.loads(
                messages[-1]["content"]
            )

            assert messages[-1]["tool_call_id"] == "call_2"

            assert result["ok"] is True

            assert "return a - b" in (
                result["data"]["content"]
            )

            return {
                "role": "assistant",
                "content": (
                    "The add function performs subtraction."
                ),
            }

    async def run():

        config = MCPServerConfig(
            name="filesystem",
            command=sys.executable,
            args=(
                "-m",
                "devagent.mcp.servers.filesystem",
                "--workspace",
                str(tmp_path),
            ),
        )

        client = MCPClient(config)

        registry = UnifiedToolRegistry(
            create_registry(tmp_path)
        )

        async with client.connect() as connection:

            await registry.add_connection(
                connection,
                {"read_file"},
            )

            agent = Agent(
                provider=FakeProvider(),
                registry=registry,
            )

            answer = await to_thread.run_sync(
                agent.run,
                "Find arithmetic bugs",
            )

            assert "subtraction" in answer

            assert agent.steps == 3

            assert agent.tool_history == [
                "list_files",
                "mcp__filesystem__read_file",
            ]

    anyio.run(run)
