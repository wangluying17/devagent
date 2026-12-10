from devagent.context.indexer import RepositoryIndexer
from devagent.context.bm25 import BM25Retriever


# define manually labeled retrieval queries
CASES = [
    (
        "maximum model rounds max_steps",
        "runtime/loop.py",
        "Agent.run",
    ),
    (
        "discover available MCP tools list_tools",
        "mcp/client.py",
        "MCPConnection.list_tools",
    ),
    (
        "MCP tool argument validation execute",
        "mcp/adapter.py",
        "UnifiedToolRegistry.execute",
    ),
    (
        "select skill matched keywords",
        "skills/selector.py",
        "SkillSelector.select",
    ),
    (
        "workspace read_file path validation",
        "tools/filesystem.py",
        "FileSystemTools.read_file",
    ),
    (
        "如何限制智能体执行轮数",
        "runtime/loop.py",
        "Agent.run",
    ),
]


def main():

    top_k = 3

    index = RepositoryIndexer(
        "src/devagent"
    ).build()

    retriever = BM25Retriever(
        index.chunks
    )

    hit_count = 0
    reciprocal_rank_sum = 0.0

    print("=== BM25 Retrieval Evaluation ===")

    print("Indexed files:", index.file_count)
    print("Code chunks:", index.chunk_count)
    print("Index issues:", len(index.issues))
    print("Index truncated:", index.truncated)

    for query, expected_path, expected_symbol in CASES:

        # verify that the labeled target exists
        target_exists = any(
            chunk.path == expected_path
            and chunk.symbol == expected_symbol
            for chunk in index.chunks
        )

        if not target_exists:

            raise RuntimeError(
                f"Missing evaluation target: "
                f"{expected_path}::{expected_symbol}"
            )

        hits = retriever.search(
            query,
            top_k=top_k,
        )

        rank = None

        print(f"\nQuery: {query}")

        for position, hit in enumerate(
            hits,
            start=1,
        ):

            print(
                f"{position}. "
                f"{hit.chunk.path} | "
                f"{hit.chunk.symbol} | "
                f"{hit.score:.4f}"
            )

            if (
                rank is None
                and hit.chunk.path == expected_path
                and hit.chunk.symbol == expected_symbol
            ):
                rank = position

        if rank is not None:

            hit_count += 1

            reciprocal_rank_sum += (
                1 / rank
            )

            print("Result: HIT")

        else:

            print("Result: MISS")

    total = len(CASES)

    hit_rate = hit_count / total

    mrr = reciprocal_rank_sum / total

    print("\n=== Evaluation Summary ===")

    print("Queries:", total)
    print("Hits:", hit_count)

    print(
        f"Hit@{top_k}: {hit_rate:.2%}"
    )

    print(
        f"MRR@{top_k}: {mrr:.4f}"
    )


if __name__ == "__main__":
    main()
