from typing import Iterable

import numpy as np

from devagent.context.embeddings import (
    EmbeddingProvider,
)

from devagent.context.models import (
    CodeChunk,
    RetrievalHit,
)


class VectorRetriever:

    def __init__(
        self,
        chunks: Iterable[CodeChunk],
        provider: EmbeddingProvider,
    ):

        self.chunks = tuple(chunks)
        self.provider = provider

        # ensure unique chunk identifiers
        ids = {
            chunk.chunk_id
            for chunk in self.chunks
        }

        if len(ids) != len(self.chunks):
            raise ValueError("Duplicate chunk IDs")

        self.doc_count = len(self.chunks)

        # avoid model inference for empty repositories
        if not self.chunks:

            self.vectors = np.empty(
                (0, 0),
                dtype=np.float32,
            )

            return

        texts = [
            self._format_chunk(chunk)
            for chunk in self.chunks
        ]

        # encode all documents using batched inference
        vectors = self.provider.embed_documents(
            texts
        )

        self.vectors = self._normalize(
            vectors,
            expected_rows=self.doc_count,
        )

    @staticmethod
    def _format_chunk(
        chunk: CodeChunk,
    ) -> str:

        # preserve searchable source metadata
        return "\n".join([
            f"Path: {chunk.path}",
            f"Symbol: {chunk.symbol}",
            chunk.content,
        ])

    @staticmethod
    def _normalize(
        vectors: np.ndarray,
        expected_rows: int,
    ) -> np.ndarray:

        # use float64 for stable norm calculation
        matrix = np.asarray(
            vectors,
            dtype=np.float64,
        )

        # validate the embedding matrix
        if (
            matrix.ndim != 2
            or matrix.shape[0] != expected_rows
            or matrix.shape[1] == 0
        ):

            raise ValueError(
                "Invalid embedding matrix shape"
            )

        if not np.isfinite(matrix).all():

            raise ValueError(
                "Embeddings must contain finite values"
            )

        # calculate one l2 norm for each vector
        norms = np.linalg.norm(
            matrix,
            axis=1,
            keepdims=True,
        )

        if (
            not np.isfinite(norms).all()
            or np.any(norms <= 0)
        ):

            raise ValueError(
                "Invalid embedding vector norm"
            )

        return (
            matrix / norms
        ).astype(np.float32)

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalHit]:

        if top_k <= 0:

            raise ValueError(
                "top_k must be greater than zero"
            )

        if not self.chunks or not query.strip():
            return []

        # encode the user query
        query_vector = np.asarray(
            self.provider.embed_query(query)
        )

        if query_vector.ndim != 1:

            raise ValueError(
                "Invalid query embedding shape"
            )

        if (
            query_vector.shape[0]
            != self.vectors.shape[1]
        ):

            raise ValueError(
                "Embedding dimension mismatch"
            )

        query_vector = self._normalize(
            query_vector.reshape(1, -1),
            expected_rows=1,
        )[0]

        # calculate exact cosine similarities
        scores = self.vectors @ query_vector

        # correct minor floating-point deviations
        scores = np.clip(
            scores,
            -1.0,
            1.0,
        )

        # apply deterministic ranking
        ranked = sorted(
            range(self.doc_count),
            key=lambda index: (
                -float(scores[index]),
                self.chunks[index].chunk_id,
            ),
        )

        return [
            RetrievalHit(
                chunk=self.chunks[index],
                score=float(scores[index]),
            )
            for index in ranked[:top_k]
        ]
