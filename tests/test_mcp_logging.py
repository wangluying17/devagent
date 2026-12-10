import asyncio
import subprocess
import sys

from devagent.mcp.client import MCPClient, MCPServerConfig


def test_mcp_requests_do_not_emit_info_logs(tmp_path, capfd):
    (tmp_path / "example.py").write_text("value = 1\n", encoding="utf-8")
    client = MCPClient(MCPServerConfig(
        name="filesystem",
        command=sys.executable,
        args=("-m", "devagent.mcp.servers.filesystem", "--workspace", str(tmp_path)),
    ))

    async def run():
        async with client.connect() as connection:
            tools = await connection.list_tools()
            assert {tool.name for tool in tools} == {"list_files", "read_file"}
            result = await connection.call_tool("read_file", {"path": "example.py"})
            assert not result.isError
            assert result.structuredContent["content"] == "value = 1\n"

    asyncio.run(run())
    assert capfd.readouterr().err == ""


def test_mcp_warning_and_error_logs_are_preserved(tmp_path):
    code = (
        "import logging, sys; "
        "from devagent.mcp.servers.filesystem import create_server; "
        "create_server(sys.argv[1]); "
        "log = logging.getLogger('mcp.server.lowlevel.server'); "
        "log.info('test-info-marker'); "
        "log.warning('test-warning-marker'); "
        "log.error('test-error-marker')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "test-info-marker" not in result.stderr
    assert "test-warning-marker" in result.stderr
    assert "test-error-marker" in result.stderr
