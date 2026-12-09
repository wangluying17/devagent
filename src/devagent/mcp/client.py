from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, AsyncIterator

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, PaginatedRequestParams, Tool


@dataclass(frozen=True)
class MCPServerConfig:

    name: str
    command: str
    args: tuple[str, ...] = field(default_factory=tuple)
    timeout_seconds: float = 30.0

    def __post_init__(self):

        if not self.name.strip():
            raise ValueError("Server name cannot be empty")

        if not self.command.strip():
            raise ValueError("Server command cannot be empty")

        if self.timeout_seconds <= 0:
            raise ValueError("Timeout must be greater than zero")


class MCPConnection:

    def __init__(
        self,
        session: ClientSession,
        server_name: str,
    ):

        self.session = session
        self.server_name = server_name

    async def list_tools(self) -> list[Tool]:

        # collect tools from all result pages
        tools: list[Tool] = []

        cursor = None
        seen_cursors: set[str] = set()

        for _ in range(100):

            if cursor is None:
                response = await self.session.list_tools()
            else:
                response = await self.session.list_tools(
                    params=PaginatedRequestParams(
                        cursor=cursor
                    )
                )

            tools.extend(response.tools)

            cursor = response.nextCursor

            # stop when the final page is reached
            if cursor is None:
                return tools

            # prevent repeated pagination cursors
            if cursor in seen_cursors:
                raise RuntimeError(
                    "Repeated MCP pagination cursor"
                )

            seen_cursors.add(cursor)

        raise RuntimeError(
            "MCP tool discovery exceeded maximum pages"
        )

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> CallToolResult:

        # validate the basic tool request
        if not name.strip():
            raise ValueError("Tool name cannot be empty")

        # preserve the original mcp result
        return await self.session.call_tool(
            name,
            arguments=arguments or {},
        )


class MCPClient:

    def __init__(self, config: MCPServerConfig):

        self.config = config

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[MCPConnection]:

        # configure the server subprocess
        server_params = StdioServerParameters(
            command=self.config.command,
            args=list(self.config.args),
        )

        # open the stdio transport
        async with stdio_client(
            server_params
        ) as (read, write):

            # create the client session
            async with ClientSession(
                read,
                write,
                read_timeout_seconds=timedelta(
                    seconds=self.config.timeout_seconds
                ),
            ) as session:

                # negotiate protocol and capabilities
                await session.initialize()

                # expose an initialized connection
                yield MCPConnection(
                    session=session,
                    server_name=self.config.name,
                )
