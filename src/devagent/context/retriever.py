import math

from collections import defaultdict
from typing import Protocol

from devagent.context.models import (
    CodeChunk,
    RetrievalHit,
)


class Retriever(Protocol):

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalHit]:
        ...


def reciprocal_rank_fusion(
    rankings: dict[str, list[RetrievalHit]],
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[RetrievalHit]:

    # validate fusion parameters
    if rrf_k < 1:
        raise ValueError(
            "rrf_k must be greater than zero"
        )

    if top_k < 1:
        raise ValueError(
            "top_k must be greater than zero"
        )

    chunks: dict[str, CodeChunk] = {}

    source_ranks: dict[
        str, dict[str, int]
    ] = defaultdict(dict)

    # collect candidates from all retrievers
    for source in sorted(rankings):

        hits = rankings[source]

        for rank, hit in enumerate(
            hits,
            start=1,
        ):

            chunk = hit.chunk
            chunk_id = chunk.chunk_id

            # prevent inconsistent corpus snapshots
            previous = chunks.get(chunk_id)

            if (
                previous is not None
                and previous != chunk
            ):

                raise ValueError(
                    f"Conflicting chunk contents: {chunk_id}"
                )

            chunks[chunk_id] = chunk

            # count each chunk once per retrieval source
            source_ranks[chunk_id].setdefault(
                source,
                rank,
            )

    fused = []

    # calculate reciprocal rank fusion scores
    for chunk_id, ranks in source_ranks.items():

        score = math.fsum(
            1.0 / (rrf_k + rank)
            for rank in ranks.values()
        )

        fused.append(
            RetrievalHit(
                chunk=chunks[chunk_id],
                score=score,
                source_ranks=tuple(
                    sorted(ranks.items())
                ),
            )
        )

    # use chunk identifiers as deterministic tie-breaks
    fused.sort(
        key=lambda hit: (
            -hit.score,
            hit.chunk.chunk_id,
        )
    )

    return fused[:top_k]


class HybridRetriever:

    def __init__(
        self,
        bm25: Retriever,
        vector: Retriever,
        candidate_k: int = 10,
        rrf_k: int = 60,
    ):

        if candidate_k < 1:
            raise ValueError(
                "candidate_k must be greater than zero"
            )

        if rrf_k < 1:
            raise ValueError(
                "rrf_k must be greater than zero"
            )

        self.bm25 = bm25
        self.vector = vector

        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalHit]:

        if top_k < 1:
            raise ValueError(
                "top_k must be greater than zero"
            )

        if not query.strip():
            return []

        # retrieve enough candidates before fusion
        depth = max(
            self.candidate_k,
            top_k,
        )

        lexical_hits = self.bm25.search(
            query,
            top_k=depth,
        )

        semantic_hits = self.vector.search(
            query,
            top_k=depth,
        )

        # combine rankings without mixing raw scores
        return reciprocal_rank_fusion(
            rankings={
                "bm25": lexical_hits,
                "embedding": semantic_hits,
            },
            rrf_k=self.rrf_k,
            top_k=top_k,
        )
