import numpy as np
import pytest

from devagent.context.models import CodeChunk
from devagent.context.vector import VectorRetriever


class FakeEmbeddingProvider:

    def __init__(
        self,
        documents,
        query=(1.0, 0.0),
    ):

        self.documents = np.asarray(documents)
        self.query = np.asarray(query)

        self.document_calls = []
        self.query_calls = []

    def embed_documents(self, texts):

        self.document_calls.append(texts)

        return self.documents

    def embed_query(self, query):

        self.query_calls.append(query)

        return self.query


def make_chunk(path, content="sample"):

    return CodeChunk(
        path=path,
        symbol="sample",
        kind="function",
        start_line=1,
        end_line=1,
        content=content,
    )


def test_vector_ranking_and_normalization():

    chunks = [
        make_chunk("a.py"),
        make_chunk("b.py"),
        make_chunk("c.py"),
    ]

    provider = FakeEmbeddingProvider([
        [10.0, 0.0],
        [1.0, 1.0],
        [0.0, 5.0],
    ])

    retriever = VectorRetriever(
        chunks,
        provider,
    )

    # verify document vectors have unit length
    assert np.allclose(
        np.linalg.norm(
            retriever.vectors,
            axis=1,
        ),
        [1.0, 1.0, 1.0],
    )

    hits = retriever.search(
        "example query",
        top_k=3,
    )

    assert [
        hit.chunk.path
        for hit in hits
    ] == [
        "a.py",
        "b.py",
        "c.py",
    ]

    assert hits[0].score == pytest.approx(1.0)

    assert hits[1].score == pytest.approx(
        1 / np.sqrt(2)
    )

    assert hits[2].score == pytest.approx(0.0)

    assert len(provider.document_calls) == 1

    assert "Path: a.py" in (
        provider.document_calls[0][0]
    )


def test_empty_corpus():

    provider = FakeEmbeddingProvider([])

    retriever = VectorRetriever(
        [],
        provider,
    )

    assert retriever.search(
        "query"
    ) == []

    assert provider.document_calls == []
    assert provider.query_calls == []


def test_empty_query():

    provider = FakeEmbeddingProvider([
        [1.0, 0.0],
    ])

    retriever = VectorRetriever(
        [make_chunk("a.py")],
        provider,
    )

    assert retriever.search("") == []
    assert retriever.search("   ") == []

    assert provider.query_calls == []


@pytest.mark.parametrize(
    "vectors",
    [
        [1.0, 2.0],
        [[1.0, 0.0], [0.0, 1.0]],
        [[0.0, 0.0]],
        [[float("nan"), 1.0]],
    ],
)
def test_invalid_document_vectors(vectors):

    provider = FakeEmbeddingProvider(
        vectors
    )

    with pytest.raises(ValueError):

        VectorRetriever(
            [make_chunk("a.py")],
            provider,
        )


def test_dimension_mismatch():

    provider = FakeEmbeddingProvider(
        documents=[[1.0, 0.0]],
        query=[1.0, 0.0, 0.0],
    )

    retriever = VectorRetriever(
        [make_chunk("a.py")],
        provider,
    )

    with pytest.raises(
        ValueError,
        match="Embedding dimension mismatch",
    ):

        retriever.search("query")


def test_duplicate_chunks_rejected():

    chunk = make_chunk("a.py")

    provider = FakeEmbeddingProvider([])

    with pytest.raises(
        ValueError,
        match="Duplicate chunk IDs",
    ):

        VectorRetriever(
            [chunk, chunk],
            provider,
        )


def test_invalid_top_k():

    provider = FakeEmbeddingProvider([])

    retriever = VectorRetriever(
        [],
        provider,
    )

    with pytest.raises(
        ValueError,
        match="top_k",
    ):

        retriever.search(
            "query",
            top_k=0,
        )


def test_negative_scores_and_ties():

    chunks = [
        make_chunk("b.py"),
        make_chunk("a.py"),
        make_chunk("c.py"),
    ]

    provider = FakeEmbeddingProvider([
        [1.0, 0.0],
        [1.0, 0.0],
        [-1.0, 0.0],
    ])

    retriever = VectorRetriever(
        chunks,
        provider,
    )

    hits = retriever.search(
        "query",
        top_k=2,
    )

    assert [
        hit.chunk.path
        for hit in hits
    ] == [
        "a.py",
        "b.py",
    ]

    hits = retriever.search(
        "query",
        top_k=3,
    )

    assert hits[-1].score == pytest.approx(
        -1.0
    )
