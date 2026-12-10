import pytest

from devagent.context.models import (
    CodeChunk,
    RetrievalHit,
)

from devagent.context.retriever import (
    HybridRetriever,
    reciprocal_rank_fusion,
)


def make_hit(
    path,
    score=1.0,
    content="sample",
):

    return RetrievalHit(
        chunk=CodeChunk(
            path=path,
            symbol="sample",
            kind="function",
            start_line=1,
            end_line=1,
            content=content,
        ),
        score=score,
    )


class FakeRetriever:

    def __init__(self, hits):

        self.hits = hits
        self.calls = []

    def search(self, query, top_k=5):

        self.calls.append(
            (query, top_k)
        )

        return self.hits[:top_k]


def test_rrf_order_and_source_ranks():

    a = make_hit("a.py", score=100.0)
    b = make_hit("b.py", score=1.0)
    c = make_hit("c.py", score=0.5)
    d = make_hit("d.py", score=0.8)

    hits = reciprocal_rank_fusion(
        {
            "bm25": [a, b, c],
            "embedding": [b, d, a],
        },
        rrf_k=60,
        top_k=4,
    )

    # rank fusion must ignore raw relevance scores
    assert [
        hit.chunk.path
        for hit in hits
    ] == [
        "b.py",
        "a.py",
        "d.py",
        "c.py",
    ]

    assert hits[0].score == pytest.approx(
        1 / 62 + 1 / 61
    )

    assert dict(
        hits[0].source_ranks
    ) == {
        "bm25": 2,
        "embedding": 1,
    }


def test_duplicate_candidates():

    a = make_hit("a.py")
    b = make_hit("b.py")

    hits = reciprocal_rank_fusion(
        {
            "bm25": [a, a, b],
            "embedding": [a],
        },
        top_k=5,
    )

    assert len(hits) == 2

    assert hits[0].chunk.path == "a.py"

    # repeated hits from one source must not add weight
    assert hits[0].score == pytest.approx(
        2 / 61
    )

    assert dict(
        hits[0].source_ranks
    ) == {
        "bm25": 1,
        "embedding": 1,
    }


def test_conflicting_chunk_contents():

    first = make_hit(
        "a.py",
        content="return 1",
    )

    second = make_hit(
        "a.py",
        content="return 2",
    )

    with pytest.raises(
        ValueError,
        match="Conflicting chunk contents",
    ):

        reciprocal_rank_fusion({
            "bm25": [first],
            "embedding": [second],
        })


def test_deterministic_ties():

    a = make_hit("a.py")
    b = make_hit("b.py")

    hits = reciprocal_rank_fusion({
        "bm25": [b],
        "embedding": [a],
    })

    assert hits[0].score == hits[1].score

    assert [
        hit.chunk.path
        for hit in hits
    ] == [
        "a.py",
        "b.py",
    ]


def test_empty_rankings():

    assert reciprocal_rank_fusion({
        "bm25": [],
        "embedding": [],
    }) == []


def test_hybrid_candidate_window():

    a = make_hit("a.py")
    b = make_hit("b.py")
    c = make_hit("c.py")

    bm25 = FakeRetriever(
        [a, b, c]
    )

    vector = FakeRetriever(
        [c, b, a]
    )

    hybrid = HybridRetriever(
        bm25=bm25,
        vector=vector,
        candidate_k=10,
    )

    hits = hybrid.search(
        "query",
        top_k=2,
    )

    assert len(hits) == 2

    assert bm25.calls == [
        ("query", 10)
    ]

    assert vector.calls == [
        ("query", 10)
    ]

    hybrid.search(
        "query",
        top_k=12,
    )

    assert bm25.calls[-1] == (
        "query",
        12,
    )

    assert vector.calls[-1] == (
        "query",
        12,
    )


def test_empty_query_skips_retrieval():

    bm25 = FakeRetriever([])
    vector = FakeRetriever([])

    hybrid = HybridRetriever(
        bm25,
        vector,
    )

    assert hybrid.search("") == []
    assert hybrid.search("   ") == []

    assert bm25.calls == []
    assert vector.calls == []


def test_single_source_results():

    a = make_hit("a.py")
    b = make_hit("b.py")

    bm25 = FakeRetriever([])
    vector = FakeRetriever([a, b])

    hybrid = HybridRetriever(
        bm25,
        vector,
    )

    hits = hybrid.search(
        "中文查询",
        top_k=2,
    )

    assert [
        hit.chunk.path
        for hit in hits
    ] == [
        "a.py",
        "b.py",
    ]

    assert hits[0].source_ranks == (
        ("embedding", 1),
    )

    assert hits[0].score == pytest.approx(
        1 / 61
    )


@pytest.mark.parametrize(
    "options",
    [
        {"candidate_k": 0},
        {"rrf_k": 0},
    ],
)
def test_invalid_configuration(options):

    with pytest.raises(ValueError):

        HybridRetriever(
            FakeRetriever([]),
            FakeRetriever([]),
            **options,
        )


def test_invalid_top_k():

    hybrid = HybridRetriever(
        FakeRetriever([]),
        FakeRetriever([]),
    )

    with pytest.raises(
        ValueError,
        match="top_k",
    ):

        hybrid.search(
            "query",
            top_k=0,
        )


def test_retriever_failure_propagates():

    class BrokenRetriever:

        def search(self, query, top_k=5):

            raise RuntimeError(
                "Embedding inference failed"
            )

    hybrid = HybridRetriever(
        FakeRetriever([]),
        BrokenRetriever(),
    )

    with pytest.raises(
        RuntimeError,
        match="Embedding inference failed",
    ):

        hybrid.search("query")
