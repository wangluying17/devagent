import json

import pytest

from devagent.context.models import (
    CodeChunk,
    RetrievalHit,
)

from devagent.context.token_counter import (
    Utf8TokenEstimator,
    count_request_tokens,
)

from devagent.context.budget import (
    BudgetConfig,
    ContextBudgetManager,
    ContextBudgetExceeded,
)


def make_hit(
    symbol,
    start=1,
    content="return value",
    path="example.py",
):

    return RetrievalHit(
        chunk=CodeChunk(
            path=path,
            symbol=symbol,
            kind="function",
            start_line=start,
            end_line=(
                start + content.count("\n")
            ),
            content=content,
        ),
        score=1.0,
    )


def make_messages():

    return [
        {
            "role": "system",
            "content": "Respect tool permissions.",
        },
        {
            "role": "user",
            "content": "Review the code.",
        },
    ]


def test_token_estimator():

    counter = Utf8TokenEstimator()

    assert counter.count("") == 0
    assert counter.count("abcd") == 2
    assert counter.count("abc") == 2
    assert counter.count("中文") == 3


def test_tool_schemas_are_counted():

    counter = Utf8TokenEstimator()

    messages = make_messages()

    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read source code.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                        },
                    },
                },
            },
        },
    ]

    without_tools = count_request_tokens(
        messages,
        [],
        counter,
    )

    with_tools = count_request_tokens(
        messages,
        tools,
        counter,
    )

    assert with_tools > without_tools


def test_base_input_overflow():

    manager = ContextBudgetManager(
        BudgetConfig(
            total_tokens=1_000,
            reserved_output_tokens=200,
        )
    )

    messages = [
        {
            "role": "user",
            "content": "x" * 5_000,
        },
    ]

    with pytest.raises(
        ContextBudgetExceeded
    ):

        manager.pack(
            messages,
            [],
            [],
        )


def test_pack_preserves_source_and_messages():

    manager = ContextBudgetManager()

    messages = make_messages()

    original = [
        dict(message)
        for message in messages
    ]

    hit = make_hit(
        "add",
        content="return a - b",
    )

    result = manager.pack(
        messages,
        [],
        [hit],
    )

    assert result.hits == (hit,)

    assert messages == original

    assert result.messages[0] == original[0]

    assert "Review the code." in (
        result.messages[-1]["content"]
    )

    records = json.loads(
        result.context_text.split("\n", 1)[1]
    )

    assert records[0]["path"] == "example.py"
    assert records[0]["start_line"] == 1

    assert records[0]["content"] == (
        "return a - b"
    )

    assert result.input_tokens == (
        manager.count_input(
            result.messages,
            [],
        )
    )

    assert result.remaining_tokens == (
        manager.config.input_limit
        - result.input_tokens
    )


def test_oversized_chunk_skipped():

    manager = ContextBudgetManager(
        BudgetConfig(
            max_context_tokens=300,
        )
    )

    large = make_hit(
        "large",
        start=1,
        content="x" * 10_000,
    )

    small = make_hit(
        "small",
        start=2,
        content="return 1",
    )

    result = manager.pack(
        make_messages(),
        [],
        [large, small],
    )

    assert result.hits == (small,)
    assert result.skipped_chunks == 1
    assert result.context_tokens <= 300


def test_symbol_diversity_and_limit():

    manager = ContextBudgetManager(
        BudgetConfig(
            max_chunks=2,
            max_per_symbol=1,
        )
    )

    first = make_hit(
        "Agent.run",
        start=1,
    )

    second = make_hit(
        "Agent.run",
        start=2,
    )

    third = make_hit(
        "Agent.__init__",
        start=3,
    )

    result = manager.pack(
        make_messages(),
        [],
        [first, second, third],
    )

    assert result.hits == (
        first,
        third,
    )


def test_duplicate_chunks_removed():

    manager = ContextBudgetManager()

    hit = make_hit("example")

    result = manager.pack(
        make_messages(),
        [],
        [hit, hit],
    )

    assert result.hits == (hit,)
    assert result.skipped_chunks == 1


def test_empty_retrieval():

    manager = ContextBudgetManager()

    messages = make_messages()

    result = manager.pack(
        messages,
        [],
        [],
    )

    assert result.hits == ()
    assert result.context_text == ""
    assert result.context_tokens == 0
    assert result.messages == messages

    assert result.input_tokens == (
        result.base_input_tokens
    )


def test_invalid_packing_message():

    manager = ContextBudgetManager()

    with pytest.raises(
        ValueError,
        match="final text user message",
    ):

        manager.pack(
            [
                {
                    "role": "tool",
                    "content": "result",
                },
            ],
            [],
            [],
        )


@pytest.mark.parametrize(
    "options",
    [
        {"total_tokens": 0},
        {"reserved_output_tokens": 12_000},
        {"max_context_tokens": -1},
    ],
)
def test_invalid_budget_configuration(options):

    with pytest.raises(ValueError):

        BudgetConfig(**options)


def test_conflicting_chunks_rejected():

    manager = ContextBudgetManager()

    first = make_hit(
        "example",
        content="return 1",
    )

    second = make_hit(
        "example",
        content="return 2",
    )

    with pytest.raises(
        ValueError,
        match="Conflicting chunk",
    ):

        manager.pack(
            make_messages(),
            [],
            [first, second],
        )


def test_total_input_budget_limits_context():

    messages = make_messages()

    baseline = ContextBudgetManager()

    base_tokens = baseline.count_input(
        messages,
        [],
    )

    manager = ContextBudgetManager(
        BudgetConfig(
            total_tokens=base_tokens + 2048,
            reserved_output_tokens=2048,
            max_context_tokens=3500,
        )
    )

    result = manager.pack(
        messages,
        [],
        [make_hit("example")],
    )

    # no input budget remains for extra evidence
    assert result.hits == ()
    assert result.remaining_tokens == 0
    assert result.input_tokens == base_tokens


def test_second_pass_fills_remaining_slots():

    first = make_hit(
        "Agent.run",
        start=1,
    )

    second = make_hit(
        "Agent.run",
        start=2,
    )

    third = make_hit(
        "Agent.__init__",
        start=3,
    )

    manager = ContextBudgetManager(
        BudgetConfig(
            max_chunks=3,
            max_per_symbol=2,
        )
    )

    result = manager.pack(
        make_messages(),
        [],
        [first, second, third],
    )

    # restore relevance order after diverse selection
    assert result.hits == (
        first,
        second,
        third,
    )
