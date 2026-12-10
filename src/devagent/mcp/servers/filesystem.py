import argparse

from pathlib import Path

from mcp.server.fastmcp import FastMCP

from devagent.tools.filesystem import FileSystemTools
from devagent.tools.registry import READ_FILE_DESCRIPTION


def create_server(workspace: str | Path) -> FastMCP:

    # initialize the existing filesystem tools
    filesystem = FileSystemTools(workspace)

    # keep routine mcp requests out of the user-facing terminal
    server = FastMCP("devagent-filesystem", log_level="WARNING")

    @server.tool()
    def list_files(path: str = ".") -> dict[str, list[str]]:
        """List supported files inside the workspace."""

        return {
            "files": filesystem.list_files(path)
        }

    @server.tool(description=READ_FILE_DESCRIPTION)
    def read_file(
        path: str,
        start_line: int | None = None,
        end_line: int | None = None
    ) -> dict[str, str]:
        """Read a file using its workspace-relative path."""
        return {
            "content": filesystem.read_file(
                path=path,
                start_line=start_line,
                end_line=end_line,
            )
        }

    return server


def main():

    # parse the server configuration
    parser = argparse.ArgumentParser(
        description="DevAgent filesystem MCP server"
    )

    parser.add_argument(
        "--workspace",
        required=True,
        help="Allowed filesystem workspace",
    )

    args = parser.parse_args()

    # create and run the server
    server = create_server(args.workspace)

    server.run(transport="stdio")


if __name__ == "__main__":
    main()
