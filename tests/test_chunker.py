import pytest

from devagent.context.chunker import SourceChunker


def test_function_and_module_context():

    source = (
        "import math\n"
        "\n"
        "def square(x):\n"
        "    return x * x\n"
    )

    chunks = SourceChunker().chunk(
        "math_utils.py",
        source,
    )

    assert len(chunks) == 2

    assert chunks[0].kind == "module_context"
    assert "import math" in chunks[0].content

    function = chunks[1]

    assert function.symbol == "square"
    assert function.kind == "function"
    assert function.start_line == 3
    assert function.end_line == 4

    assert function.chunk_id == (
        "math_utils.py:3-4"
    )


def test_class_method_chunking():

    source = (
        "class Calculator:\n"
        "    precision = 2\n"
        "\n"
        "    def add(self, a, b):\n"
        "        return a + b\n"
        "\n"
        "    def subtract(self, a, b):\n"
        "        return a - b\n"
    )

    chunks = SourceChunker().chunk(
        "calculator.py",
        source,
    )

    assert len(chunks) == 3

    assert chunks[0].kind == "class_context"
    assert chunks[0].symbol == "Calculator"

    assert "precision = 2" in (
        chunks[0].content
    )

    methods = [
        chunk
        for chunk in chunks
        if chunk.kind == "method"
    ]

    assert [chunk.symbol for chunk in methods] == [
        "Calculator.add",
        "Calculator.subtract",
    ]


def test_decorated_async_function():

    source = (
        "@register_tool\n"
        "async def read_file(path):\n"
        "    return path\n"
    )

    chunks = SourceChunker().chunk(
        "tools.py",
        source,
    )

    assert len(chunks) == 1

    chunk = chunks[0]

    assert chunk.symbol == "read_file"
    assert chunk.start_line == 1
    assert chunk.end_line == 3

    assert chunk.content.startswith(
        "@register_tool"
    )


def test_oversized_function_chunking():

    source = (
        "def large_function():\n"
        + "    value = 1\n" * 25
        + "    return value\n"
    )

    chunks = SourceChunker(
        max_lines=10
    ).chunk(
        "large.py",
        source,
    )

    assert len(chunks) == 3

    assert all(
        chunk.symbol == "large_function"
        for chunk in chunks
    )

    assert all(
        chunk.end_line
        - chunk.start_line
        + 1 <= 10
        for chunk in chunks
    )

    assert [
        (chunk.start_line, chunk.end_line)
        for chunk in chunks
    ] == [
        (1, 10),
        (11, 20),
        (21, 27),
    ]


def test_syntax_error_fallback():

    source = "def broken(:\n    return 1\n"

    chunks = SourceChunker().chunk(
        "broken.py",
        source,
    )

    assert len(chunks) == 1

    assert chunks[0].kind == "fallback"

    assert "def broken(" in (
        chunks[0].content
    )


def test_document_chunking():

    source = "\n".join([
        "first",
        "second",
        "third",
        "fourth",
        "fifth",
    ])

    chunks = SourceChunker(
        max_lines=2
    ).chunk(
        "README.md",
        source,
    )

    assert len(chunks) == 3

    assert all(
        chunk.kind == "document"
        for chunk in chunks
    )

    assert chunks[-1].content == "fifth"


def test_empty_source():

    chunker = SourceChunker()

    assert chunker.chunk(
        "empty.py",
        "",
    ) == []

    assert chunker.chunk(
        "empty.txt",
        "  \n  ",
    ) == []


def test_invalid_chunk_size():

    with pytest.raises(
        ValueError,
        match="max_lines",
    ):

        SourceChunker(max_lines=0)
