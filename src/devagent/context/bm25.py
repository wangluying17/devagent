import math

from collections import Counter, defaultdict
from typing import Iterable

from devagent.context.models import (
    CodeChunk,
    RetrievalHit,
)

from devagent.context.tokenizer import CodeTokenizer


class BM25Retriever:

    def __init__(
        self,
        chunks: Iterable[CodeChunk],
        k1: float = 1.2,
        b: float = 0.75,
    ):

        # validate ranking parameters
        if not math.isfinite(k1) or k1 <= 0:
            raise ValueError(
                "k1 must be greater than zero"
            )

        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError(
                "b must be between zero and one"
            )

        self.k1 = k1
        self.b = b

        self.chunks = tuple(chunks)

        # ensure unique chunk identifiers
        ids = {
            chunk.chunk_id
            for chunk in self.chunks
        }

        if len(ids) != len(self.chunks):
            raise ValueError("Duplicate chunk IDs")

        self.doc_count = len(self.chunks)

        self.doc_lengths: list[int] = []

        self.postings: dict[
            str, dict[int, int]
        ] = defaultdict(dict)

        # build the inverted index
        self._build_index()

        self.avgdl = (
            sum(self.doc_lengths) / self.doc_count
            if self.doc_count
            else 0.0
        )

    def _build_index(self) -> None:

        for doc_id, chunk in enumerate(
            self.chunks
        ):

            # index both metadata and source content
            text = "\n".join([
                chunk.path,
                chunk.symbol,
                chunk.content,
            ])

            tokens = CodeTokenizer.tokenize(text)

            self.doc_lengths.append(
                len(tokens)
            )

            frequencies = Counter(tokens)

            # store document-level term frequencies
            for term, frequency in frequencies.items():

                self.postings[term][doc_id] = (
                    frequency
                )

    def _idf(self, term: str) -> float:

        # count documents containing the term
        df = len(
            self.postings.get(term, {})
        )

        if df == 0:
            return 0.0

        return math.log1p(
            (
                self.doc_count - df + 0.5
            ) / (
                df + 0.5
            )
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalHit]:

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero"
            )

        if not self.chunks or self.avgdl == 0:
            return []

        # count each query term once
        terms = sorted(set(
            CodeTokenizer.tokenize(query)
        ))

        scores: dict[
            int, float
        ] = defaultdict(float)

        # score only documents containing query terms
        for term in terms:

            posting = self.postings.get(term)

            if not posting:
                continue

            idf = self._idf(term)

            for doc_id, tf in posting.items():

                length = self.doc_lengths[doc_id]

                normalization = self.k1 * (
                    1 - self.b
                    + self.b * length / self.avgdl
                )

                score = idf * (
                    tf * (self.k1 + 1)
                ) / (
                    tf + normalization
                )

                scores[doc_id] += score

        # sort by relevance with a deterministic tie-break
        ranked = sorted(
            scores.items(),
            key=lambda item: (
                -item[1],
                self.chunks[item[0]].chunk_id,
            ),
        )

        return [
            RetrievalHit(
                chunk=self.chunks[doc_id],
                score=score,
            )
            for doc_id, score in ranked[:top_k]
        ]
