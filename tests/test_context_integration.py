import json

from copy import deepcopy
from types import SimpleNamespace

import pytest

from devagent import cli

from devagent.context.budget import (
    BudgetConfig,
    ContextBudgetManager,
    ContextBudgetExceeded,
)

from devagent.context.engine import (
    ContextEngine,
    create_context_engine,
)

from devagent.runtime.loop import Agent

from devagent.runtime.metrics import TokenUsage

from devagent.tools.registry import create_registry


class FakeProvider:

    def __init__(
        self,
        responses,
        usages=None,
    ):

        self.responses = iter(responses)

        self.usages = iter(
            usages or []
        )

        self.last_usage = None

        self.calls = []

    def complete(
        self,
        messages,
        tools=None,
    ):

        self.calls.append({
            "messages": deepcopy(messages),
            "tools": deepcopy(tools),
        })

        self.last_usage = next(
            self.usages,
            None,
        )

        return next(self.responses)


class FakeRegistry:

    def __init__(
        self,
        results=None,
    ):

        self.results = iter(
            results or []
        )

    def schemas(self):

        return []

    def execute(self, name, arguments):

        return next(self.results)


def answer(content="Task completed."):

    return {
        "role": "assistant",
        "content": content,
    }


def tool_call(
    call_id,
    name="read_file",
    path="calculator.py",
):

    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps({
                        "path": path,
                    }),
                },
            }
        ],
    }


@pytest.fixture
def workspace(tmp_path):

    (tmp_path / "calculator.py").write_text(
        "def add(a, b):\n"
        "    return a - b\n",
        encoding="utf-8",
    )

    return tmp_path


def test_usage_extraction():

    response = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
        )
    )

    usage = TokenUsage.from_response(
        response
    )

    assert usage == TokenUsage(
        100,
        20,
        120,
    )

    assert TokenUsage.from_response(
        SimpleNamespace(usage=None)
    ) is None

    assert TokenUsage.from_response(
        SimpleNamespace(
            usage=SimpleNamespace(
                prompt_tokens=100
            )
        )
    ) is None


def test_baseline_execution_without_context():

    provider = FakeProvider([
        answer(),
    ])

    agent = Agent(
        provider,
        FakeRegistry(),
    )

    assert agent.run("Review code") == (
        "Task completed."
    )

    assert agent.context_info is None

    assert len(agent.round_metrics) == 1

    metrics = agent.round_metrics[0]

    assert metrics.usage is None

    assert metrics.estimated_raw_tokens == (
        metrics.estimated_input_tokens
    )

    assert metrics.compacted_results == 0


def test_initial_retrieval_injection(workspace):

    engine = create_context_engine(
        workspace,
        mode="bm25",
    )

    provider = FakeProvider([
        answer(),
    ])

    agent = Agent(
        provider=provider,
        registry=create_registry(workspace),
        context_engine=engine,
    )

    agent.run("Review add function")

    messages = provider.calls[0]["messages"]

    assert "Review add function" in (
        messages[1]["content"]
    )

    assert "Retrieved workspace evidence" in (
        messages[1]["content"]
    )

    assert "return a - b" in (
        messages[1]["content"]
    )

    assert agent.context_info.mode == "bm25"

    assert agent.context_info.indexed_files == 1

    assert agent.context_info.selected_chunks == 1


def test_budget_only_mode(workspace):

    engine = create_context_engine(
        workspace,
        mode="none",
        token_budget=12_000,
    )

    assert engine is not None
    assert engine.retriever is None

    provider = FakeProvider([
        answer(),
    ])

    agent = Agent(
        provider=provider,
        registry=create_registry(workspace),
        context_engine=engine,
    )

    agent.run("Review code")

    assert agent.context_info.mode == "none"

    assert agent.context_info.selected_chunks == 0

    assert agent.round_metrics[0].compacted_results == 0


def test_runtime_history_compression():

    first_result = json.dumps({
        "ok": True,
        "data": "x" * 2200,
    })

    second_result = json.dumps({
        "ok": True,
        "data": "y" * 1200,
    })

    provider = FakeProvider(
        responses=[
            tool_call("call_1"),
            tool_call("call_2"),
            answer(),
        ],
        usages=[
            TokenUsage(100, 10, 110),
            TokenUsage(200, 20, 220),
            TokenUsage(300, 30, 330),
        ],
    )

    registry = FakeRegistry([
        first_result,
        second_result,
    ])

    engine = ContextEngine(
        budget=ContextBudgetManager(
            BudgetConfig(
                total_tokens=3848,
                reserved_output_tokens=2048,
            )
        )
    )

    agent = Agent(
        provider=provider,
        registry=registry,
        context_engine=engine,
    )

    assert agent.run("Review code") == (
        "Task completed."
    )

    assert agent.steps == 3

    # preserve the first complete tool result in round two
    second_request = (
        provider.calls[1]["messages"]
    )

    assert second_request[-1]["content"] == (
        first_result
    )

    # compact the old result before round three
    third_request = (
        provider.calls[2]["messages"]
    )

    compacted = json.loads(
        third_request[3]["content"]
    )

    assert compacted["compacted"] is True

    assert third_request[3]["tool_call_id"] == (
        "call_1"
    )

    # preserve the latest complete result
    assert third_request[-1]["content"] == (
        second_result
    )

    assert third_request[-1]["tool_call_id"] == (
        "call_2"
    )

    assert all(
        item.estimated_input_tokens <= 1800
        for item in agent.round_metrics
    )

    assert agent.round_metrics[-1].compacted_results == 1

    assert (
        agent.round_metrics[-1]
        .estimated_saved_tokens > 0
    )

    assert sum(
        item.usage.prompt_tokens
        for item in agent.round_metrics
    ) == 600


def test_budget_overflow_blocks_model():

    provider = FakeProvider([
        answer(),
    ])

    engine = ContextEngine(
        budget=ContextBudgetManager(
            BudgetConfig(
                total_tokens=3000,
                reserved_output_tokens=2048,
            )
        )
    )

    agent = Agent(
        provider=provider,
        registry=FakeRegistry(),
        context_engine=engine,
    )

    with pytest.raises(
        ContextBudgetExceeded
    ):

        agent.run("x" * 10_000)

    assert provider.calls == []


@pytest.mark.parametrize(
    "use_mcp",
    [False, True],
)
def test_cli_context_integration(
    workspace,
    monkeypatch,
    capsys,
    use_mcp,
):

    tool_name = (
        "mcp__filesystem__read_file"
        if use_mcp
        else "read_file"
    )

    provider = FakeProvider(
        responses=[
            tool_call(
                "call_1",
                name=tool_name,
            ),
            answer(
                "The add function performs subtraction."
            ),
        ],
        usages=[
            TokenUsage(100, 10, 110),
            TokenUsage(200, 20, 220),
        ],
    )

    monkeypatch.setattr(
        cli,
        "load_settings",
        lambda: object(),
    )

    monkeypatch.setattr(
        cli,
        "DeepSeekProvider",
        lambda settings: provider,
    )

    arguments = [
        "Review add function",
        "--workspace",
        str(workspace),
        "--retrieval",
        "bm25",
        "--token-budget",
        "12000",
    ]

    if use_mcp:

        arguments.append("--mcp")

    assert cli.main(arguments) == 0

    captured = capsys.readouterr()

    assert "subtraction" in captured.out

    assert "Retrieval mode: bm25" in captured.err

    assert "Selected chunks: 1" in captured.err

    assert "Model rounds: 2" in captured.err

    assert tool_name in captured.err

    assert (
        "Actual API prompt tokens: 300"
        in captured.err
    )

    assert (
        "Actual API total tokens: 330"
        in captured.err
    )

    # verify that both retrieval evidence and tool results reach the model
    assert "return a - b" in (
        provider.calls[0]["messages"][1]["content"]
    )

    tool_result = json.loads(
        provider.calls[1]["messages"][-1]["content"]
    )

    assert tool_result["ok"] is True


def test_invalid_token_budget(
    workspace,
    monkeypatch,
    capsys,
):

    def forbid_api():

        raise AssertionError(
            "API settings should not be loaded"
        )

    monkeypatch.setattr(
        cli,
        "load_settings",
        forbid_api,
    )

    result = cli.main([
        "Review code",
        "--workspace",
        str(workspace),
        "--token-budget",
        "2048",
    ])

    assert result == 1

    assert "Invalid output token reservation" in (
        capsys.readouterr().err
    )


def test_retrieval_requires_workspace():

    with pytest.raises(SystemExit) as error:

        cli.main([
            "Review code",
            "--retrieval",
            "bm25",
        ])

    assert error.value.code == 2
