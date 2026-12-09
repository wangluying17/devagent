import argparse

from statistics import mean

from eval_bm25 import CASES

from devagent.context.indexer import RepositoryIndexer
from devagent.context.bm25 import BM25Retriever
from devagent.context.embeddings import E5EmbeddingProvider
from devagent.context.vector import VectorRetriever
from devagent.context.retriever import HybridRetriever

from devagent.context.budget import (
    BudgetConfig,
    ContextBudgetManager,
)

from devagent.runtime.loop import DEFAULT_SYSTEM_PROMPT
from devagent.tools.registry import create_registry


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--workspace",
        required=True,
    )

    args = parser.parse_args()

    index = RepositoryIndexer(
        args.workspace
    ).build()

    if (
        index.file_count != 26
        or index.chunk_count != 128
        or index.issues
        or index.truncated
    ):

        raise RuntimeError(
            "Expected the frozen evaluation corpus"
        )

    bm25 = BM25Retriever(
        index.chunks
    )

    vector = VectorRetriever(
        index.chunks,
        E5EmbeddingProvider(),
    )

    hybrid = HybridRetriever(
        bm25,
        vector,
    )

    # use identical tools for both configurations
    tools = create_registry(
        args.workspace
    ).schemas()

    baseline = ContextBudgetManager(
        BudgetConfig(
            total_tokens=1_000_000,
            max_context_tokens=900_000,
            max_chunks=10,
            max_per_symbol=10,
        )
    )

    managed = ContextBudgetManager()

    before = []
    after = []

    baseline_hits = 0
    managed_hits = 0

    print("=== Context Packing Evaluation ===")

    for query, path, symbol in CASES:

        messages = [
            {
                "role": "system",
                "content": DEFAULT_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": query,
            },
        ]

        hits = hybrid.search(
            query,
            top_k=10,
        )

        raw = baseline.pack(
            messages,
            tools,
            hits,
        )

        packed = managed.pack(
            messages,
            tools,
            hits,
        )

        before.append(raw.input_tokens)
        after.append(packed.input_tokens)

        raw_hit = any(
            hit.chunk.path == path
            and hit.chunk.symbol == symbol
            for hit in raw.hits
        )

        packed_hit = any(
            hit.chunk.path == path
            and hit.chunk.symbol == symbol
            for hit in packed.hits
        )

        baseline_hits += int(raw_hit)
        managed_hits += int(packed_hit)

        print(f"\nQuery: {query}")

        print(
            "Chunks:",
            len(raw.hits),
            "->",
            len(packed.hits),
        )

        print(
            "Estimated input tokens:",
            raw.input_tokens,
            "->",
            packed.input_tokens,
        )

        print(
            "Target retained:",
            raw_hit,
            "->",
            packed_hit,
        )

    reduction = (
        1 - sum(after) / sum(before)
    ) * 100

    print("\n=== Summary ===")

    print(
        f"Baseline mean input: "
        f"{mean(before):.2f}"
    )

    print(
        f"Managed mean input: "
        f"{mean(after):.2f}"
    )

    print(
        f"Estimated input reduction: "
        f"{reduction:.2f}%"
    )

    print(
        f"Baseline target coverage: "
        f"{baseline_hits}/{len(CASES)}"
    )

    print(
        f"Managed target coverage: "
        f"{managed_hits}/{len(CASES)}"
    )

    print(
        "Token figures are estimates, "
        "not API usage measurements."
    )


if __name__ == "__main__":
    main()
