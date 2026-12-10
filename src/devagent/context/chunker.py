import ast

from pathlib import Path

from devagent.context.models import CodeChunk


FUNCTION_NODES = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
)


class SourceChunker:

    def __init__(self, max_lines: int = 60):

        if max_lines <= 0:
            raise ValueError(
                "max_lines must be greater than zero"
            )

        self.max_lines = max_lines

    @staticmethod
    def _start_line(node) -> int:

        # include decorators in the source range
        decorators = getattr(
            node,
            "decorator_list",
            [],
        )

        return min([
            node.lineno,
            *[
                decorator.lineno
                for decorator in decorators
            ],
        ])

    def _emit(
        self,
        chunks: list[CodeChunk],
        lines: list[str],
        path: str,
        symbol: str,
        kind: str,
        start: int,
        end: int,
    ) -> None:

        # ignore empty source ranges
        if start > end:
            return

        # split oversized regions into smaller chunks
        for first in range(
            start,
            end + 1,
            self.max_lines,
        ):

            last = min(
                first + self.max_lines - 1,
                end,
            )

            content = "\n".join(
                lines[first - 1:last]
            )

            # skip whitespace-only chunks
            if not content.strip():
                continue

            chunks.append(
                CodeChunk(
                    path=path,
                    symbol=symbol,
                    kind=kind,
                    start_line=first,
                    end_line=last,
                    content=content,
                )
            )

    def _chunk_class(
        self,
        chunks: list[CodeChunk],
        lines: list[str],
        path: str,
        node: ast.ClassDef,
    ) -> None:

        # identify direct class methods
        methods = [
            item
            for item in node.body
            if isinstance(
                item,
                FUNCTION_NODES,
            )
        ]

        cursor = self._start_line(node)
        end = node.end_lineno

        if not methods:

            self._emit(
                chunks,
                lines,
                path,
                node.name,
                "class",
                cursor,
                end,
            )

            return

        for method in methods:

            start = self._start_line(method)

            # preserve class declarations and attributes
            self._emit(
                chunks,
                lines,
                path,
                node.name,
                "class_context",
                cursor,
                start - 1,
            )

            # preserve method source code
            self._emit(
                chunks,
                lines,
                path,
                f"{node.name}.{method.name}",
                "method",
                start,
                method.end_lineno,
            )

            cursor = method.end_lineno + 1

        # preserve the remaining class content
        self._emit(
            chunks,
            lines,
            path,
            node.name,
            "class_context",
            cursor,
            end,
        )

    def chunk(
        self,
        path: str,
        source: str,
    ) -> list[CodeChunk]:

        if not source.strip():
            return []

        # normalize physical line endings
        source = source.replace(
            "\r\n",
            "\n",
        ).replace(
            "\r",
            "\n",
        )

        lines = source.split("\n")

        if lines[-1] == "":
            lines.pop()

        chunks: list[CodeChunk] = []

        # use line-based chunking for non-python files
        if Path(path).suffix.lower() != ".py":

            self._emit(
                chunks,
                lines,
                path,
                Path(path).stem,
                "document",
                1,
                len(lines),
            )

            return chunks

        try:

            tree = ast.parse(
                source,
                filename=path,
            )

        except SyntaxError:

            # preserve invalid code for debugging tasks
            self._emit(
                chunks,
                lines,
                path,
                "<module>",
                "fallback",
                1,
                len(lines),
            )

            return chunks

        cursor = 1

        # process top-level functions and classes
        for node in tree.body:

            if not isinstance(
                node,
                (*FUNCTION_NODES, ast.ClassDef),
            ):
                continue

            start = self._start_line(node)
            end = node.end_lineno

            # preserve imports and module-level statements
            self._emit(
                chunks,
                lines,
                path,
                "<module>",
                "module_context",
                cursor,
                start - 1,
            )

            if isinstance(node, ast.ClassDef):

                self._chunk_class(
                    chunks,
                    lines,
                    path,
                    node,
                )

            else:

                self._emit(
                    chunks,
                    lines,
                    path,
                    node.name,
                    "function",
                    start,
                    end,
                )

            cursor = end + 1

        # preserve remaining module-level content
        self._emit(
            chunks,
            lines,
            path,
            "<module>",
            "module_context",
            cursor,
            len(lines),
        )

        return chunks
