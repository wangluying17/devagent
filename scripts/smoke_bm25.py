from devagent.context.indexer import RepositoryIndexer
from devagent.context.bm25 import BM25Retriever


def print_results(retriever, query, top_k=3):

    print(f"\nQuery: {query}")

    hits = retriever.search(
        query,
        top_k=top_k,
    )

    for rank, hit in enumerate(
        hits,
        start=1,
    ):

        print(
            f"\nRank {rank} | "
            f"Score: {hit.score:.4f}"
        )

        print("Path:", hit.chunk.path)
        print("Symbol:", hit.chunk.symbol)

        print(
            "Lines:",
            hit.chunk.start_line,
            "-",
            hit.chunk.end_line,
        )

        print(hit.chunk.content)

    return hits


def main():

    print("=== Step 1: Build Calculator Index ===")

    index = RepositoryIndexer(
        "examples/calculator"
    ).build()

    retriever = BM25Retriever(
        index.chunks
    )

    print("Documents:", retriever.doc_count)

    print(
        "Vocabulary:",
        len(retriever.postings),
    )

    print(
        "Average document length:",
        round(retriever.avgdl, 2),
    )

    print("\n=== Step 2: Retrieve Functions ===")

    hits = print_results(
        retriever,
        "divide zero",
    )

    assert hits
    assert hits[0].chunk.symbol == "divide"

    hits = print_results(
        retriever,
        "multiply",
    )

    assert hits
    assert hits[0].chunk.symbol == "multiply"

    print("\n=== Step 3: No Match ===")

    hits = retriever.search(
        "unmatchedxyz123"
    )

    assert hits == []

    print("PASS: No unrelated results")

    print("\n=== Step 4: Search DevAgent Repository ===")

    index = RepositoryIndexer(
        "src/devagent"
    ).build()

    retriever = BM25Retriever(
        index.chunks
    )

    print("Indexed files:", index.file_count)
    print("Code chunks:", index.chunk_count)

    queries = [
        "max_steps",
        "MCPConnection list_tools",
        "SkillRegistry discover",
        "CodeTokenizer tokenize",
    ]

    for query in queries:

        hits = print_results(
            retriever,
            query,
            top_k=2,
        )

        assert hits

    print("\nAll BM25 smoke tests passed.")


if __name__ == "__main__":
    main()
