import os

from pathlib import Path
from typing import Iterator

from devagent.context.chunker import SourceChunker

from devagent.context.models import (
    CodeChunk,
    IndexIssue,
    RepositoryIndex,
)

from devagent.tools.filesystem import FileSystemTools


SUPPORTED_EXTENSIONS = {
    ".py",
    ".md",
    ".txt",
}


EXCLUDED_DIRECTORIES = {
    "__pycache__",
    "node_modules",
    "venv",
    "build",
    "dist",
}


class RepositoryIndexer:

    def __init__(
        self,
        workspace: str | Path,
        max_files: int = 500,
        max_lines: int = 60,
    ):

        if max_files <= 0:
            raise ValueError(
                "max_files must be greater than zero"
            )

        self.workspace = Path(
            workspace
        ).resolve()

        # reuse existing workspace access controls
        self.filesystem = FileSystemTools(
            self.workspace
        )

        self.chunker = SourceChunker(
            max_lines=max_lines
        )

        self.max_files = max_files

    def _iter_files(
        self,
        issues: list[IndexIssue],
    ) -> Iterator[Path]:

        def on_error(error):

            # record directory traversal failures
            issues.append(
                IndexIssue(
                    path=".",
                    reason=(
                        "Directory scan failed: "
                        f"{type(error).__name__}"
                    ),
                )
            )

        # walk without following symbolic links
        for current, directories, files in os.walk(
            self.workspace,
            topdown=True,
            followlinks=False,
            onerror=on_error,
        ):

            current_path = Path(current)

            # prune excluded directories
            directories[:] = sorted(
                name
                for name in directories
                if not name.startswith(".")
                and name not in EXCLUDED_DIRECTORIES
                and not (
                    current_path / name
                ).is_symlink()
            )

            # process files in deterministic order
            for name in sorted(files):

                if name.startswith("."):
                    continue

                path = current_path / name

                if path.is_symlink():
                    continue

                if path.suffix not in (
                    SUPPORTED_EXTENSIONS
                ):
                    continue

                if not path.is_file():
                    continue

                yield path

    def build(self) -> RepositoryIndex:

        chunks: list[CodeChunk] = []
        indexed_files: list[str] = []
        issues: list[IndexIssue] = []

        attempted = 0
        truncated = False

        for path in self._iter_files(issues):

            # enforce the indexing file budget
            if attempted >= self.max_files:

                truncated = True
                break

            attempted += 1

            relative_path = path.relative_to(
                self.workspace
            ).as_posix()

            try:

                # reuse the validated read-only file tool
                source = self.filesystem.read_file(
                    relative_path
                )

            except (ValueError, OSError) as error:

                issues.append(
                    IndexIssue(
                        path=relative_path,
                        reason=(
                            "Read rejected: "
                            f"{type(error).__name__}"
                        ),
                    )
                )

                continue

            # convert source code into searchable chunks
            file_chunks = self.chunker.chunk(
                relative_path,
                source,
            )

            chunks.extend(file_chunks)

            indexed_files.append(
                relative_path
            )

        return RepositoryIndex(
            chunks=tuple(chunks),
            indexed_files=tuple(indexed_files),
            issues=tuple(issues),
            truncated=truncated,
        )
