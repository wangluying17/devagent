import pytest

from devagent.context.models import CodeChunk
from devagent.context.bm25 import BM25Retriever
from devagent.context.indexer import RepositoryIndexer


def make_chunk(path, content, symbol="sample"):

    return CodeChunk(
        path=path,
        symbol=symbol,
        kind="function",
        start_line=1,
        end_line=1,
        content=content,
    )


def test_exact_identifier_retrieval():

    chunks = [
        make_chunk(
            "runtime.py",
            "value = max_steps",
        ),
        make_chunk(
            "calculator.py",
            "return a + b",
        ),
    ]

    retriever = BM25Retriever(chunks)

    hits = retriever.search(
        "max steps"
    )

    assert hits[0].chunk.path == "runtime.py"


def test_rare_term_has_higher_weight():

    chunks = [
        make_chunk("a.py", "rare"),
        make_chunk("b.py", "common"),
        make_chunk("c.py", "common"),
    ]

    retriever = BM25Retriever(chunks)

    assert (
        retriever._idf("rare")
        > retriever._idf("common")
    )

    hits = retriever.search(
        "rare common"
    )

    assert hits[0].chunk.path == "a.py"


def test_document_length_normalization():

    chunks = [
        make_chunk(
            "a.py",
            "timeout",
        ),
        make_chunk(
            "b.py",
            "timeout " + "unrelated " * 30,
        ),
    ]

    retriever = BM25Retriever(chunks)

    hits = retriever.search(
        "timeout"
    )

    assert hits[0].chunk.path == "a.py"
    assert hits[0].score > hits[1].score


def test_repeated_query_terms():

    chunks = [
        make_chunk(
            "a.py",
            "timeout timeout",
        ),
        make_chunk(
            "b.py",
            "timeout",
        ),
    ]

    retriever = BM25Retriever(chunks)

    assert retriever.search(
        "timeout"
    ) == retriever.search(
        "timeout timeout"
    )


def test_no_matching_terms():

    retriever = BM25Retriever([
        make_chunk("a.py", "return value"),
    ])

    assert retriever.search(
        "unmatchedword"
    ) == []

    assert retriever.search("") == []


def test_empty_corpus():

    retriever = BM25Retriever([])

    assert retriever.search(
        "anything"
    ) == []


def test_top_k_and_deterministic_ties():

    chunks = [
        make_chunk("c.py", "timeout"),
        make_chunk("b.py", "timeout"),
        make_chunk("a.py", "timeout"),
    ]

    retriever = BM25Retriever(chunks)

    hits = retriever.search(
        "timeout",
        top_k=2,
    )

    assert len(hits) == 2

    assert [
        hit.chunk.path
        for hit in hits
    ] == [
        "a.py",
        "b.py",
    ]


@pytest.mark.parametrize(
    "k1, b",
    [
        (0, 0.75),
        (1.2, -0.1),
        (1.2, 1.1),
    ],
)
def test_invalid_parameters(k1, b):

    with pytest.raises(ValueError):

        BM25Retriever(
            [],
            k1=k1,
            b=b,
        )


def test_duplicate_chunks_rejected():

    chunk = make_chunk(
        "a.py",
        "timeout",
    )

    with pytest.raises(
        ValueError,
        match="Duplicate chunk IDs",
    ):

        BM25Retriever([
            chunk,
            chunk,
        ])


def test_invalid_top_k():

    retriever = BM25Retriever([])

    with pytest.raises(
        ValueError,
        match="top_k",
    ):

        retriever.search(
            "timeout",
            top_k=0,
        )


def test_repository_retrieval(tmp_path):

    (tmp_path / "auth.py").write_text(
        "def validate_token(token):\n"
        "    return token is not None\n",
        encoding="utf-8",
    )

    (tmp_path / "calculator.py").write_text(
        "def add(a, b):\n"
        "    return a + b\n",
        encoding="utf-8",
    )

    index = RepositoryIndexer(
        tmp_path
    ).build()

    retriever = BM25Retriever(
        index.chunks
    )

    hits = retriever.search(
        "validate token"
    )

    assert hits[0].chunk.path == "auth.py"

    assert (
        hits[0].chunk.symbol
        == "validate_token"
    )

    assert hits[0].chunk.start_line == 1
    assert hits[0].chunk.end_line == 2
