import json
import re

from copy import deepcopy
from dataclasses import dataclass

from anyio import from_thread
from jsonschema import Draft202012Validator, ValidationError
from referencing import Registry
from mcp.types import CallToolResult, Tool

from devagent.mcp.client import MCPConnection
from devagent.tools.registry import ToolRegistry


@dataclass(frozen=True)
class MCPToolBinding:

    name: str
    tool: Tool
    connection: MCPConnection
    validator: Draft202012Validator


class UnifiedToolRegistry:

    def __init__(self, local_registry: ToolRegistry):

        self.local_registry = local_registry

        # preserve the local tool definitions
        self._local_schemas = deepcopy(
            local_registry.schemas()
        )

        self._local_names = {
            schema["function"]["name"]
            for schema in self._local_schemas
        }

        self._mcp_tools: dict[str, MCPToolBinding] = {}

    @staticmethod
    def _make_name(
        server_name: str,
        tool_name: str,
    ) -> str:

        # create a namespaced function name
        name = f"mcp__{server_name}__{tool_name}"

        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
            raise ValueError(
                f"Invalid MCP function name: {name}"
            )

        return name

    async def add_connection(
        self,
        connection: MCPConnection,
        allowed_tools: set[str],
    ) -> None:

        # discover tools from the connected server
        tools = await connection.list_tools()

        discovered = {tool.name for tool in tools}

        missing = allowed_tools - discovered

        if missing:
            raise ValueError(
                f"Allowed tools not found: {sorted(missing)}"
            )

        pending = {}

        for tool in tools:

            # expose only explicitly approved tools
            if tool.name not in allowed_tools:
                continue

            name = self._make_name(
                connection.server_name,
                tool.name,
            )

            # prevent tool name collisions
            if (
                name in self._local_names
                or name in self._mcp_tools
                or name in pending
            ):
                raise ValueError(
                    f"Tool name collision: {name}"
                )

            schema = deepcopy(tool.inputSchema)

            if schema.get("type") != "object":
                raise ValueError(
                    f"Unsupported input schema: {name}"
                )

            # validate the discovered schema
            Draft202012Validator.check_schema(schema)

            # disable automatic remote schema retrieval
            validator = Draft202012Validator(
                schema,
                registry=Registry(),
            )

            pending[name] = MCPToolBinding(
                name=name,
                tool=tool,
                connection=connection,
                validator=validator,
            )

        # register tools only after validation succeeds
        self._mcp_tools.update(pending)

    def schemas(self) -> list[dict]:

        # preserve the existing local function schemas
        schemas = deepcopy(self._local_schemas)

        for name, binding in self._mcp_tools.items():

            schemas.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": (
                        binding.tool.description
                        or f"MCP tool from {binding.connection.server_name}"
                    ),
                    "parameters": deepcopy(
                        binding.validator.schema
                    ),
                },
            })

        return schemas

    @staticmethod
    def _encode(payload: dict) -> str:

        return json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
        )

    @classmethod
    def _normalize_result(
        cls,
        result: CallToolResult,
    ) -> str:

        # collect text content from the mcp result
        texts = [
            item.text
            for item in result.content
            if item.type == "text"
        ]

        if result.isError:
            return cls._encode({
                "ok": False,
                "error": "\n".join(texts)
                or "MCP tool execution failed",
            })

        # prefer structured results
        if result.structuredContent is not None:
            return cls._encode({
                "ok": True,
                "data": result.structuredContent,
            })

        # reject unsupported non-text content
        if any(
            item.type != "text"
            for item in result.content
        ):
            return cls._encode({
                "ok": False,
                "error": "Unsupported MCP content type",
            })

        # support servers returning plain text
        return cls._encode({
            "ok": True,
            "data": "\n".join(texts),
        })

    def execute(
        self,
        name: str,
        arguments: str,
    ) -> str:

        # route local tools to the existing registry
        if name in self._local_names:
            return self.local_registry.execute(
                name,
                arguments,
            )

        binding = self._mcp_tools.get(name)

        if binding is None:
            return self._encode({
                "ok": False,
                "error": f"Unknown tool: {name}",
            })

        try:

            # parse model-generated arguments
            args = json.loads(arguments)

            if not isinstance(args, dict):
                raise ValueError(
                    "Tool arguments must be an object"
                )

            # reject non-standard json values
            json.dumps(args, allow_nan=False)

            # validate arguments against the mcp schema
            binding.validator.validate(args)

        except (ValueError, ValidationError):

            return self._encode({
                "ok": False,
                "error": "Invalid tool arguments",
            })

        except Exception:

            return self._encode({
                "ok": False,
                "error": "MCP schema validation failed",
            })

        try:

            # bridge the worker thread to the event loop
            result = from_thread.run(
                binding.connection.call_tool,
                binding.tool.name,
                args,
            )

            return self._normalize_result(result)

        except Exception as error:

            return self._encode({
                "ok": False,
                "error": (
                    "MCP execution failed: "
                    f"{type(error).__name__}"
                ),
            })
