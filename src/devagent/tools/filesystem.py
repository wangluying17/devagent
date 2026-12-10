from pathlib import Path


class FileSystemTools:
    allowed_extensions = {".py", ".md", ".txt"}

    excluded_dirs = {
        "__pycache__",
        "node_modules",
        "venv",
    }

    def __init__(self, workspace: str | Path):
        self.workspace = Path(workspace).resolve()

        if not self.workspace.is_dir():
            raise ValueError("Workspace does not exist")

    def read_file(
        self,
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:

        # preserve backward compatibility
        if start_line is None and end_line is None:

            return self._read_full_file(path)

        # require a complete and valid line range
        if (
            type(start_line) is not int
            or type(end_line) is not int
        ):

            raise ValueError(
                "Both start_line and end_line "
                "must be integers"
            )

        if start_line < 1:

            raise ValueError(
                "start_line must be greater than zero"
            )

        if end_line < start_line:

            raise ValueError(
                "end_line must not be smaller "
                "than start_line"
            )

        # reuse existing filesystem security checks
        content = self._read_full_file(path)

        normalized = (
            content
            .replace("\r\n", "\n")
            .replace("\r", "\n")
        )

        lines = normalized.split("\n")

        if lines and lines[-1] == "":
            lines.pop()

        if start_line > len(lines):

            raise ValueError(
                f"start_line exceeds file length: "
                f"{len(lines)} lines"
            )

        limit = min(end_line, len(lines), start_line + 99)
        selected: list[str] = []
        result = ""
        for number in range(start_line, limit + 1):
            line = f"{number}: {lines[number - 1]}"
            truncated = number < end_line
            next_line = number + 1 if truncated and number < len(lines) else None
            header = (
                f"[requested: {start_line}-{end_line}; returned: {start_line}-{number}; "
                f"truncated: {str(truncated).lower()}; next_start_line: {next_line}]"
            )
            candidate = "\n".join([header, *selected, line])
            if len(candidate.encode("utf-8")) > 4000:
                if not selected:
                    raise ValueError("A single numbered line exceeds the 4000-byte limit")
                break
            selected.append(line)
            result = candidate
        return result

    def _resolve_path(self, path: str) -> Path:
        # validate relative paths
        relative_path = Path(path)

        if relative_path.is_absolute():
            raise ValueError("Absolute paths are not allowed")

        for part in relative_path.parts:
            if (
                part == ".."
                or part.startswith(".")
                or part in self.excluded_dirs
            ):
                raise ValueError("Path is not allowed")

        # reject symbolic links along the requested path
        candidate = self.workspace

        for part in relative_path.parts:
            candidate = candidate / part

            if candidate.is_symlink():
                raise ValueError("Symbolic links are not allowed")

        resolved = candidate.resolve()

        # prevent access outside the workspace
        if not resolved.is_relative_to(self.workspace):
            raise ValueError("Path is outside the workspace")

        return resolved

    def list_files(self, path: str = ".") -> list[str]:
        # list supported files inside the workspace
        directory = self._resolve_path(path)

        if not directory.is_dir():
            raise ValueError("Path is not a directory")

        files = []

        for file in sorted(directory.rglob("*")):
            if not file.is_file():
                continue

            relative_path = file.relative_to(self.workspace)

            try:
                self._resolve_path(str(relative_path))
            except ValueError:
                continue

            if file.suffix.lower() not in self.allowed_extensions:
                continue

            files.append(relative_path.as_posix())

            if len(files) >= 100:
                break

        return files

    def _read_full_file(self, path: str) -> str:
        # validate the requested file
        file = self._resolve_path(path)

        if not file.is_file():
            raise ValueError("File does not exist")

        if file.suffix.lower() not in self.allowed_extensions:
            raise ValueError("Unsupported file type")

        # limit file size
        with file.open("rb") as stream:
            content = stream.read(20_001)

        if len(content) > 20_000:
            raise ValueError("File is too large")

        return content.decode("utf-8")
