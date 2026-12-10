import hashlib
import json

from copy import deepcopy

import pytest

from devagent.context.budget import (
    BudgetConfig,
    ContextBudgetManager,
    ContextBudgetExceeded,
)

from devagent.context.compressor import (
    CompressionConfig,
    ContextCompressor,
)


def make_messages():

    return [
        {
            "role": "system",
            "content": "Respect tool permissions.",
        },
        {
            "role": "user",
            "content": "Review source code.",
        },
    ]


def append_round(messages, ids, contents):

    messages.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": "{}",
                },
            }
            for call_id in ids
        ],
    })

    for call_id, content in zip(ids, contents):

        messages.append({
            "role": "tool",
            "tool_call_id": call_id,
            "content": content,
        })


def make_history():

    messages = make_messages()

    append_round(
        messages,
        ["call_1"],
        [
            json.dumps({
                "ok": True,
                "data": "x" * 10_000,
            })
        ],
    )

    append_round(
        messages,
        ["call_2"],
        [
            json.dumps({
                "ok": True,
                "data": "recent result",
            })
        ],
    )

    return messages


def make_compressor(
    input_limit=1500,
    preview_chars=256,
):

    budget = ContextBudgetManager(
        BudgetConfig(
            total_tokens=input_limit + 2048,
            reserved_output_tokens=2048,
        )
    )

    return ContextCompressor(
        budget=budget,
        config=CompressionConfig(
            preview_chars=preview_chars,
        ),
    )


def test_under_budget_preserves_messages():

    messages = make_messages()

    compressor = ContextCompressor()

    result = compressor.compress(
        messages,
        [],
    )

    assert result.messages == messages
    assert result.messages is not messages

    assert result.compacted_results == 0
    assert result.saved_tokens == 0
    assert result.reduction_rate == 0


def test_compression_preserves_recent_round():

    messages = make_history()

    original = deepcopy(messages)

    compressor = make_compressor()

    result = compressor.compress(
        messages,
        [],
    )

    assert messages == original

    assert result.messages[:3] == original[:3]

    assert result.messages[-2:] == original[-2:]

    assert len(result.messages) == len(original)

    assert result.compacted_results == 1

    assert result.saved_tokens > 0

    assert result.compressed_tokens <= 1500

    assert result.messages[3]["tool_call_id"] == "call_1"

    record = json.loads(
        result.messages[3]["content"]
    )

    raw = original[3]["content"].encode("utf-8")

    assert record["compacted"] is True

    assert record["original_bytes"] == len(raw)

    assert record["sha256"] == (
        hashlib.sha256(raw).hexdigest()
    )

    assert record["preview"] == (
        original[3]["content"][:256]
    )


def test_multiple_calls_preserve_pairing():

    messages = make_messages()

    append_round(
        messages,
        ["call_1", "call_2"],
        ["a" * 10_000, "b" * 10_000],
    )

    append_round(
        messages,
        ["call_3", "call_4"],
        ["recent one", "recent two"],
    )

    compressor = make_compressor()

    result = compressor.compress(
        messages,
        [],
    )

    assert result.compacted_results == 2

    assert result.messages[-3:] == messages[-3:]

    assert [
        item["tool_call_id"]
        for item in result.messages
        if item["role"] == "tool"
    ] == [
        "call_1",
        "call_2",
        "call_3",
        "call_4",
    ]

    assert result.compressed_tokens <= 1500


def test_original_error_status_preserved():

    messages = make_history()

    messages[3]["content"] = json.dumps({
        "ok": False,
        "error": "failure " * 2000,
    })

    result = make_compressor().compress(
        messages,
        [],
    )

    record = json.loads(
        result.messages[3]["content"]
    )

    assert record["compacted"] is True

    assert record["original_ok"] is False


def test_metadata_only_fallback():

    messages = make_history()

    # determine the metadata-only request size
    minimum = make_compressor(
        preview_chars=0
    ).compress(
        messages,
        [],
    )

    compressor = make_compressor(
        input_limit=minimum.compressed_tokens,
        preview_chars=256,
    )

    result = compressor.compress(
        messages,
        [],
    )

    record = json.loads(
        result.messages[3]["content"]
    )

    assert "preview" not in record

    assert result.compacted_results == 1

    assert result.compressed_tokens <= (
        minimum.compressed_tokens
    )


def test_protected_context_overflow():

    messages = make_messages()

    append_round(
        messages,
        ["call_1"],
        ["x" * 30_000],
    )

    compressor = make_compressor()

    # the newest round cannot be compacted
    with pytest.raises(ContextBudgetExceeded):

        compressor.compress(
            messages,
            [],
        )


def test_emergency_recent_compaction():
    messages = make_messages()
    content = json.dumps({"ok": True, "data": "x" * 20_000})
    append_round(messages, ["call_1"], [content])
    original = deepcopy(messages)
    compressor = make_compressor(input_limit=1500)

    with pytest.raises(ContextBudgetExceeded):
        compressor.compress(messages, [])

    result = compressor.compress(messages, [], allow_recent=True)
    assert messages == original
    assert result.messages[:3] == original[:3]
    assert result.messages[3]["role"] == "tool"
    assert result.messages[3]["tool_call_id"] == "call_1"
    assert result.compressed_tokens <= 1500
    assert result.compacted_results == 1
    record = json.loads(result.messages[3]["content"])
    assert record["compacted"] is True
    assert record["original_ok"] is True
    assert record["sha256"] == hashlib.sha256(content.encode()).hexdigest()


@pytest.mark.parametrize(
    "problem",
    [
        "missing_result",
        "orphan_result",
        "wrong_call_id",
        "duplicate_call_id",
    ],
)
def test_invalid_tool_history(problem):

    messages = make_history()

    if problem == "missing_result":

        messages.pop()

    elif problem == "orphan_result":

        messages.append({
            "role": "tool",
            "tool_call_id": "orphan",
            "content": "invalid",
        })

    elif problem == "wrong_call_id":

        messages[-1]["tool_call_id"] = "unknown"

    elif problem == "duplicate_call_id":

        messages[2]["tool_calls"].append(
            deepcopy(
                messages[2]["tool_calls"][0]
            )
        )

    with pytest.raises(ValueError):

        make_compressor().compress(
            messages,
            [],
        )


@pytest.mark.parametrize(
    "options",
    [
        {"keep_recent_rounds": 0},
        {"preview_chars": -1},
    ],
)
def test_invalid_compression_config(options):

    with pytest.raises(ValueError):

        CompressionConfig(**options)
