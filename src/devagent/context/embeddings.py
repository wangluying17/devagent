from typing import Protocol

import numpy as np


DEFAULT_EMBEDDING_MODEL = (
    "intfloat/multilingual-e5-small"
)

DEFAULT_MODEL_REVISION = (
    "0a1c1d9ee03224db176563ffcfbc3bbc38f35266"
)


class EmbeddingProvider(Protocol):

    def embed_documents(
        self,
        texts: list[str],
    ) -> np.ndarray:
        ...

    def embed_query(
        self,
        query: str,
    ) -> np.ndarray:
        ...


class E5EmbeddingProvider:

    def __init__(
        self,
        device: str = "cpu",
        batch_size: int = 16,
    ):

        if batch_size <= 0:
            raise ValueError(
                "batch_size must be greater than zero"
            )

        # load optional dependencies only when needed
        try:
            from sentence_transformers import (
                SentenceTransformer,
            )

        except ImportError as error:

            raise RuntimeError(
                'Install semantic dependencies with '
                'pip install -e ".[semantic]"'
            ) from error

        self.batch_size = batch_size

        # load a pinned model revision
        self.model = SentenceTransformer(
            DEFAULT_EMBEDDING_MODEL,
            revision=DEFAULT_MODEL_REVISION,
            device=device,
            trust_remote_code=False,
            model_kwargs={
                "use_safetensors": True,
            },
        )

        self.dimension = (
            self.model.get_sentence_embedding_dimension()
        )

        # explicitly enforce the supported input length
        self.model.max_seq_length = 512

    def _encode(
        self,
        texts: list[str],
    ) -> np.ndarray:

        if not texts:

            return np.empty(
                (0, self.dimension),
                dtype=np.float32,
            )

        # perform batched local model inference
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )

        return np.asarray(
            vectors,
            dtype=np.float32,
        )

    def embed_documents(
        self,
        texts: list[str],
    ) -> np.ndarray:

        # apply the e5 passage prefix
        passages = [
            f"passage: {text}"
            for text in texts
        ]

        return self._encode(passages)

    def embed_query(
        self,
        query: str,
    ) -> np.ndarray:

        # apply the e5 query prefix
        vectors = self._encode([
            f"query: {query}"
        ])

        return vectors[0]
