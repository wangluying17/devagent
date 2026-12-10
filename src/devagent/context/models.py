from dataclasses import dataclass


@dataclass(frozen=True)
class CodeChunk:

    path: str
    symbol: str
    kind: str
    start_line: int
    end_line: int
    content: str

    @property
    def chunk_id(self) -> str:

        return (
            f"{self.path}:"
            f"{self.start_line}-{self.end_line}"
        )


@dataclass(frozen=True)
class IndexIssue:

    path: str
    reason: str


@dataclass(frozen=True)
class RepositoryIndex:

    chunks: tuple[CodeChunk, ...]
    indexed_files: tuple[str, ...]
    issues: tuple[IndexIssue, ...]
    truncated: bool

    @property
    def file_count(self) -> int:

        return len(self.indexed_files)

    @property
    def chunk_count(self) -> int:

        return len(self.chunks)

@dataclass(frozen=True)
class RetrievalHit:

    chunk: CodeChunk
    score: float
    source_ranks: tuple[tuple[str, int], ...] = ()
