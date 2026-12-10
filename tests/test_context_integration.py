import json
import hashlib

from copy import deepcopy
from pathlib import Path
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
from devagent.context.models import CodeChunk, RetrievalHit
from devagent.context.token_counter import Utf8TokenEstimator, count_request_tokens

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
        tool_choice=None,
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


def test_evidence_eviction_before_recent_compaction():
    budget = ContextBudgetManager(BudgetConfig(total_tokens=3848))
    engine = ContextEngine(budget=budget)
    messages = [{"role": "system", "content": "system"},
                {"role": "user", "content": "Review source"}]
    hit = RetrievalHit(CodeChunk("a.py", "f", "function", 1, 1, "x" * 2400), 1.0)
    packed = budget.pack(messages, [], [hit])
    assert len(packed.hits) == 1
    history = [*messages, tool_call("call_1"),
               {"role": "tool", "tool_call_id": "call_1", "content": "y" * 1800}]
    original = deepcopy(history)
    result, evicted, saved = engine.fit_round(history, [], packed)
    assert evicted == 1
    assert saved > 0
    assert result.compacted_results == 0
    assert result.messages[-1] == history[-1]
    assert result.messages[1] == messages[1]
    assert history == original
    assert result.compressed_tokens <= 1800


@pytest.mark.parametrize("mode", ["none", "bm25"])
def test_mcp_large_file_budget(tmp_path, monkeypatch, capsys, mode):
    content = "# " + "x" * 19_900 + "\n"
    (tmp_path / "large.py").write_text(content, encoding="utf-8")
    provider = FakeProvider([tool_call("call_1", "mcp__filesystem__read_file", "large.py"), answer()])
    monkeypatch.setattr(cli, "load_settings", lambda: object())
    monkeypatch.setattr(cli, "DeepSeekProvider", lambda settings: provider)
    assert cli.main(["Read large file", "--workspace", str(tmp_path), "--mcp",
                     "--retrieval", mode, "--token-budget", "12000"]) == 0
    captured = capsys.readouterr()
    assert "Task completed." in captured.out
    assert len(provider.calls) == 2
    request = provider.calls[1]
    assert count_request_tokens(request["messages"], request["tools"], Utf8TokenEstimator()) <= 9952
    result = request["messages"][-1]
    assert result["role"] == "tool" and result["tool_call_id"] == "call_1"
    record = json.loads(result["content"])
    assert record["compacted"] is True
    assert record["original_ok"] is True
    expected = json.dumps({"ok": True, "data": {"content": content}}, ensure_ascii=False, allow_nan=False)
    assert record["sha256"] == hashlib.sha256(expected.encode()).hexdigest()


def test_mcp_runtime_source_budget(monkeypatch):
    workspace = Path(__file__).resolve().parents[1] / "src" / "devagent"
    source = (workspace / "cli.py").read_text(encoding="utf-8")
    provider = FakeProvider([
        tool_call("call_1", "mcp__filesystem__read_file", "cli.py"), answer(),
    ])
    monkeypatch.setattr(cli, "load_settings", lambda: object())
    monkeypatch.setattr(cli, "DeepSeekProvider", lambda settings: provider)
    assert cli.main(["Explain how model execution rounds are limited", "--workspace",
                     str(workspace), "--mcp", "--retrieval", "bm25",
                     "--token-budget", "12000"]) == 0
    assert len(provider.calls) == 2
    request = provider.calls[1]
    assert count_request_tokens(request["messages"], request["tools"], Utf8TokenEstimator()) <= 9952
    result = request["messages"][-1]
    assert result["role"] == "tool" and result["tool_call_id"] == "call_1"
    payload = json.loads(result["content"])
    if payload.get("compacted"):
        expected = json.dumps({"ok": True, "data": {"content": source}}, ensure_ascii=False, allow_nan=False)
        assert payload["original_ok"] is True
        assert payload["sha256"] == hashlib.sha256(expected.encode()).hexdigest()
    else:
        assert payload["ok"] is True
        assert payload["data"]["content"] == source


@pytest.mark.parametrize("use_mcp", [False, True])
def test_line_range_tool(workspace, monkeypatch, use_mcp):
    name = "mcp__filesystem__read_file" if use_mcp else "read_file"
    response = tool_call("call_1", name)
    response["tool_calls"][0]["function"]["arguments"] = json.dumps({
        "path": "calculator.py", "start_line": 2, "end_line": 2})
    provider = FakeProvider([response, answer()])
    monkeypatch.setattr(cli, "load_settings", lambda: object())
    monkeypatch.setattr(cli, "DeepSeekProvider", lambda settings: provider)
    args = ["Read line", "--workspace", str(workspace)]
    if use_mcp:
        args.append("--mcp")
    assert cli.main(args) == 0
    result = json.loads(provider.calls[1]["messages"][-1]["content"])
    assert result["ok"] is True
    value = result["data"]["content"] if use_mcp else result["data"]
    assert value.endswith("\n2:     return a - b")
    assert "requested: 2-2; returned: 2-2; truncated: false; next_start_line: None" in value


@pytest.mark.parametrize("use_mcp", [False, True])
def test_invalid_line_ranges(tmp_path, monkeypatch, use_mcp):
    (tmp_path / "small.py").write_text("a\nb\n", encoding="utf-8")
    (tmp_path / "long.py").write_text("x" * 4001, encoding="utf-8")
    (tmp_path / "huge.py").write_text("x" * 20001, encoding="utf-8")
    (tmp_path / ".hidden.py").write_text("hidden", encoding="utf-8")
    (tmp_path / "link.py").symlink_to(tmp_path / "small.py")
    bad = [
        {"path": "small.py", "start_line": 0, "end_line": 1},
        {"path": "small.py", "start_line": 2, "end_line": 1},
        {"path": "small.py", "start_line": 1},
        {"path": "small.py", "start_line": 3, "end_line": 3},
        {"path": "long.py", "start_line": 1, "end_line": 1},
        {"path": "small.py", "start_line": "1", "end_line": 1},
        {"path": "../outside.py", "start_line": 1, "end_line": 1},
        {"path": ".hidden.py", "start_line": 1, "end_line": 1},
        {"path": "huge.py", "start_line": 1, "end_line": 1},
        {"path": "link.py", "start_line": 1, "end_line": 1},
    ]
    name = "mcp__filesystem__read_file" if use_mcp else "read_file"
    calls = [{"id": f"call_{i}", "type": "function", "function": {
        "name": name, "arguments": json.dumps(args)}} for i, args in enumerate(bad)]
    provider = FakeProvider([{"role": "assistant", "content": None, "tool_calls": calls}, answer()])
    monkeypatch.setattr(cli, "load_settings", lambda: object())
    monkeypatch.setattr(cli, "DeepSeekProvider", lambda settings: provider)
    args = ["Read lines", "--workspace", str(tmp_path)]
    if use_mcp:
        args.append("--mcp")
    assert cli.main(args) == 0
    results = provider.calls[1]["messages"][-len(bad):]
    assert len(results) == len(bad)
    assert all(json.loads(item["content"])["ok"] is False for item in results)
