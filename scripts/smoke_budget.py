from devagent.context.indexer import RepositoryIndexer
from devagent.context.bm25 import BM25Retriever

from devagent.context.budget import (
    BudgetConfig,
    ContextBudgetManager,
    ContextBudgetExceeded,
)

from devagent.runtime.loop import DEFAULT_SYSTEM_PROMPT
from devagent.tools.registry import create_registry


def main():

    print("=== Step 1: Build Retrieval Index ===")

    workspace = "src/devagent"

    index = RepositoryIndexer(
        workspace
    ).build()

    retriever = BM25Retriever(
        index.chunks
    )

    query = (
        "maximum model rounds max_steps"
    )

    hits = retriever.search(
        query,
        top_k=10,
    )

    assert hits

    print("Retrieved chunks:", len(hits))

    print("\n=== Step 2: Prepare Request ===")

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

    tools = create_registry(
        workspace
    ).schemas()

    config = BudgetConfig(
        total_tokens=12_000,
        reserved_output_tokens=2_048,
        max_context_tokens=3_500,
        max_chunks=8,
        max_per_symbol=2,
    )

    manager = ContextBudgetManager(
        config=config
    )

    print("\n=== Step 3: Pack Retrieved Context ===")

    packed = manager.pack(
        messages,
        tools,
        hits,
    )

    print(
        "Input limit:",
        config.input_limit,
    )

    print(
        "Base input tokens:",
        packed.base_input_tokens,
    )

    print(
        "Context tokens:",
        packed.context_tokens,
    )

    print(
        "Final input tokens:",
        packed.input_tokens,
    )

    print(
        "Remaining tokens:",
        packed.remaining_tokens,
    )

    print(
        "Selected chunks:",
        len(packed.hits),
    )

    print(
        "Skipped chunks:",
        packed.skipped_chunks,
    )

    assert packed.hits

    assert (
        packed.input_tokens
        <= config.input_limit
    )

    assert (
        packed.context_tokens
        <= config.max_context_tokens
    )

    assert messages[-1]["content"] == query

    print("\n=== Step 4: Inspect Selected Evidence ===")

    for position, hit in enumerate(
        packed.hits,
        start=1,
    ):

        print(
            f"{position}. "
            f"{hit.chunk.path} | "
            f"{hit.chunk.symbol} | "
            f"{hit.chunk.start_line}-"
            f"{hit.chunk.end_line}"
        )

    print("\n=== Step 5: Tight Context Budget ===")

    constrained = ContextBudgetManager(
        config=BudgetConfig(
            max_context_tokens=250,
            max_chunks=2,
        )
    )

    result = constrained.pack(
        messages,
        tools,
        hits,
    )

    print(
        "Selected under tight budget:",
        len(result.hits),
    )

    assert result.context_tokens <= 250
    assert len(result.hits) <= 2

    print("\n=== Step 6: Overflow Protection ===")

    oversized = [
        {
            "role": "user",
            "content": "x" * 30_000,
        },
    ]

    try:

        manager.pack(
            oversized,
            tools,
            hits,
        )

    except ContextBudgetExceeded:

        print("PASS: Oversized input rejected")

    else:

        raise AssertionError(
            "Expected budget overflow rejection"
        )

    print("\nAll budget smoke tests passed.")


if __name__ == "__main__":
    main()
