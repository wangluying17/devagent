from devagent.context.indexer import RepositoryIndexer
from devagent.context.bm25 import BM25Retriever
from devagent.context.embeddings import E5EmbeddingProvider
from devagent.context.vector import VectorRetriever
from devagent.context.retriever import HybridRetriever


def main():

    print("=== Step 1: Build Repository Index ===")

    index = RepositoryIndexer(
        "src/devagent"
    ).build()

    print("Files:", index.file_count)
    print("Chunks:", index.chunk_count)

    print("\n=== Step 2: Initialize Retrievers ===")

    bm25 = BM25Retriever(
        index.chunks
    )

    provider = E5EmbeddingProvider()

    vector = VectorRetriever(
        index.chunks,
        provider,
    )

    hybrid = HybridRetriever(
        bm25=bm25,
        vector=vector,
        candidate_k=10,
        rrf_k=60,
    )

    print("\n=== Step 3: Hybrid Retrieval ===")

    queries = [
        "maximum model rounds max_steps",
        "How does the agent prevent infinite execution?",
        "discover available MCP tools list_tools",
        "如何限制智能体执行轮数",
        "如何发现MCP工具",
    ]

    for query in queries:

        print(f"\nQuery: {query}")

        hits = hybrid.search(
            query,
            top_k=3,
        )

        for rank, hit in enumerate(
            hits,
            start=1,
        ):

            print(
                f"{rank}. "
                f"{hit.chunk.path} | "
                f"{hit.chunk.symbol} | "
                f"RRF={hit.score:.6f}"
            )

            print(
                "   Source ranks:",
                dict(hit.source_ranks),
            )

            print(
                "   Lines:",
                hit.chunk.start_line,
                "-",
                hit.chunk.end_line,
            )

        assert len(hits) == 3

        ids = {
            hit.chunk.chunk_id
            for hit in hits
        }

        assert len(ids) == len(hits)

        assert all(
            hit.source_ranks
            for hit in hits
        )

        assert all(
            hit.score > 0
            for hit in hits
        )

    print("\n=== Step 4: Empty Query ===")

    assert hybrid.search("") == []

    print("PASS: Empty query handled")

    print("\nAll hybrid smoke tests passed.")


if __name__ == "__main__":
    main()
