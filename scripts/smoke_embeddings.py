from time import perf_counter

from devagent.context.embeddings import (
    E5EmbeddingProvider,
)

from devagent.context.indexer import (
    RepositoryIndexer,
)

from devagent.context.vector import (
    VectorRetriever,
)


def main():

    print("=== Step 1: Load Embedding Model ===")

    start = perf_counter()

    provider = E5EmbeddingProvider(
        device="cpu",
        batch_size=16,
    )

    print("Dimension:", provider.dimension)

    print(
        "Model load time:",
        round(perf_counter() - start, 3),
        "seconds",
    )

    assert provider.dimension == 384

    print("\n=== Step 2: Build Repository Index ===")

    index = RepositoryIndexer(
        "src/devagent"
    ).build()

    print("Files:", index.file_count)
    print("Chunks:", index.chunk_count)
    print("Issues:", len(index.issues))

    print("\n=== Step 3: Build Vector Index ===")

    start = perf_counter()

    retriever = VectorRetriever(
        index.chunks,
        provider,
    )

    print(
        "Vector matrix:",
        retriever.vectors.shape,
    )

    print(
        "Index build time:",
        round(perf_counter() - start, 3),
        "seconds",
    )

    assert retriever.vectors.shape == (
        index.chunk_count,
        384,
    )

    print("\n=== Step 4: Semantic Retrieval ===")

    queries = [
        "How does the agent prevent infinite execution?",
        "How are tools discovered from an external server?",
        "如何限制智能体执行轮数",
        "如何发现MCP工具",
    ]

    for query in queries:

        print(f"\nQuery: {query}")

        start = perf_counter()

        hits = retriever.search(
            query,
            top_k=3,
        )

        elapsed = (
            perf_counter() - start
        ) * 1000

        for rank, hit in enumerate(
            hits,
            start=1,
        ):

            print(
                f"{rank}. "
                f"{hit.chunk.path} | "
                f"{hit.chunk.symbol} | "
                f"{hit.score:.4f}"
            )

            assert -1 <= hit.score <= 1

        print(
            f"Query latency: {elapsed:.2f} ms"
        )

        assert len(hits) == 3

    print("\n=== Step 5: Empty Query ===")

    assert retriever.search("") == []

    print("PASS: Empty query handled")

    print("\nAll embedding smoke tests passed.")


if __name__ == "__main__":
    main()
