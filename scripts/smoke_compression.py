import json

from copy import deepcopy

from devagent.context.budget import (
    BudgetConfig,
    ContextBudgetManager,
    ContextBudgetExceeded,
)

from devagent.context.compressor import (
    CompressionConfig,
    ContextCompressor,
)

from devagent.runtime.loop import DEFAULT_SYSTEM_PROMPT


def append_round(messages, number):

    call_id = f"call_{number}"

    messages.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": json.dumps({
                        "path": f"module_{number}.py",
                    }),
                },
            },
        ],
    })

    # simulate a large source-code result
    source = (
        "def example():\n"
        + "    value = value + 1  # sample evidence\n"
        * 220
        + "    return value\n"
    )

    messages.append({
        "role": "tool",
        "tool_call_id": call_id,
        "content": json.dumps({
            "ok": True,
            "data": source,
        }),
    })


def main():

    budget = ContextBudgetManager(
        BudgetConfig()
    )

    compressor = ContextCompressor(
        budget=budget,
        config=CompressionConfig(
            keep_recent_rounds=1,
            preview_chars=256,
        ),
    )

    messages = [
        {
            "role": "system",
            "content": DEFAULT_SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": "Review the source code.",
        },
    ]

    tools = []

    print("=== Step 1: Simulate Agent Execution ===")

    print(
        "Input budget:",
        budget.config.input_limit,
    )

    print("\n=== Step 2: Dynamic Compression ===")

    for number in range(1, 6):

        append_round(
            messages,
            number,
        )

        original = deepcopy(messages)

        result = compressor.compress(
            messages,
            tools,
        )

        print(f"\nRound: {number}")

        print(
            "Original estimated tokens:",
            result.original_tokens,
        )

        print(
            "Compressed estimated tokens:",
            result.compressed_tokens,
        )

        print(
            "Compacted results:",
            result.compacted_results,
        )

        print(
            f"Reduction: "
            f"{result.reduction_rate:.2%}"
        )

        # protect the raw history
        assert messages == original

        # preserve the recent tool-call round
        assert result.messages[-2:] == original[-2:]

        # preserve message count and order
        assert len(result.messages) == len(messages)

        assert [
            item["role"]
            for item in result.messages
        ] == [
            item["role"]
            for item in original
        ]

        # enforce the estimated input budget
        assert (
            result.compressed_tokens
            <= budget.config.input_limit
        )

    assert result.compacted_results > 0

    print("\n=== Step 3: Inspect Compacted Result ===")

    for item in result.messages:

        if item.get("role") != "tool":
            continue

        content = json.loads(item["content"])

        if content.get("compacted"):

            print(
                "Tool call ID:",
                item["tool_call_id"],
            )

            print(
                "Original bytes:",
                content["original_bytes"],
            )

            print(
                "SHA-256:",
                content["sha256"],
            )

            print(
                "Original success:",
                content.get("original_ok"),
            )

            break

    print("\n=== Step 4: Overflow Protection ===")

    oversized = [
        {
            "role": "system",
            "content": DEFAULT_SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": "x" * 30_000,
        },
    ]

    try:

        compressor.compress(
            oversized,
            [],
        )

    except ContextBudgetExceeded:

        print("PASS: Uncompressible input rejected")

    else:

        raise AssertionError(
            "Expected budget overflow rejection"
        )

    print("\nAll compression smoke tests passed.")


if __name__ == "__main__":
    main()
