import sys

from types import SimpleNamespace

import numpy as np

from devagent.context.embeddings import (
    E5EmbeddingProvider,
)


def test_e5_provider_encoding(monkeypatch):

    class FakeModel:

        def __init__(self, *args, **kwargs):

            assert kwargs["trust_remote_code"] is False

            assert kwargs["model_kwargs"] == {
                "use_safetensors": True,
            }

            self.calls = []

        def get_sentence_embedding_dimension(self):

            return 384

        def encode(self, texts, **kwargs):

            assert kwargs["batch_size"] == 16

            self.calls.append(texts)

            return np.ones(
                (len(texts), 384),
                dtype=np.float32,
            )

    # replace the optional model library
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(
            SentenceTransformer=FakeModel,
        ),
    )

    provider = E5EmbeddingProvider()

    documents = provider.embed_documents([
        "source code",
        "candidate profile",
    ])

    query = provider.embed_query(
        "代码审查"
    )

    assert documents.shape == (2, 384)
    assert query.shape == (384,)

    assert provider.model.calls == [
        [
            "passage: source code",
            "passage: candidate profile",
        ],
        ["query: 代码审查"],
    ]

    assert provider.embed_documents(
        []
    ).shape == (0, 384)

    assert provider.model.max_seq_length == 512
