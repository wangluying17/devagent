import json

import pytest

from devagent import cli
from devagent.context.budget import ContextBudgetExceeded
from devagent.runtime.harness import ExecutionFailure, ExecutionResult
from devagent.runtime.metrics import RoundMetrics, TokenUsage


@pytest.mark.parametrize("use_mcp", [False, True])
def test_mcp_failure_preserves_partial_metrics(tmp_path, monkeypatch, capsys, use_mcp):
    class FakeProvider:
        def __init__(self):
            self.calls = 0
            self.last_usage = None

        def complete(self, messages, tools=None, tool_choice=None):
            self.calls += 1
            self.last_usage = TokenUsage(100, 20, 120)
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "mcp__filesystem__read_file" if use_mcp else "read_file",
                        "arguments": json.dumps({"path": "../" + "x" * 24000}),
                    },
                }],
            }

    provider = FakeProvider()
    monkeypatch.setattr(cli, "load_settings", lambda: None)
    monkeypatch.setattr(cli, "DeepSeekProvider", lambda settings: provider)
    args = ["Inspect files", "--workspace", str(tmp_path), "--token-budget", "12000"]
    if use_mcp:
        args.append("--mcp")

    assert cli.main(args) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert provider.calls == 1
    assert "Failure type: ContextBudgetExceeded" in output.err
    assert "limit is 9952" in output.err
    assert "Partial attempted model rounds: 1" in output.err
    assert "Partial completed model rounds: 1" in output.err
    assert "Partial completed tool calls: 1" in output.err
    assert "Partial API usage coverage: 1/1 rounds" in output.err
    assert "Partial API prompt tokens: 100" in output.err
    assert "Partial API total tokens: 120" in output.err
    assert "x" * 100 not in output.err


def test_nested_failures_preserve_all_errors_and_metrics(capsys):
    result = ExecutionResult("", 2, ["read_file"], round_metrics=(
        RoundMetrics(1, 300, 250, 0, TokenUsage(100, 20, 120)),
        RoundMetrics(2, 200, 180, 0, None),
    ))
    failure = ExecutionFailure(ContextBudgetExceeded("Estimated input requires 10000 tokens; limit is 9952"), result)
    cli.print_error(ExceptionGroup("outer", [failure, ExceptionGroup("inner", [failure, ValueError("private value")])]))
    error = capsys.readouterr().err
    assert error.count("=== Partial Execution Metrics ===") == 1
    assert "Partial API usage coverage: 1/2 rounds" in error
    assert "Partial API prompt tokens: 100" in error
    assert "Failure type: ValueError" in error
    assert "private value" not in error


def test_missing_usage_is_not_zero(capsys):
    result = ExecutionResult("", 1, [], round_metrics=(RoundMetrics(1, 20, 20, 0),))
    cli.print_partial_metrics(result)
    error = capsys.readouterr().err
    assert "Partial API usage coverage: 0/1 rounds" in error
    assert "Partial API usage: unavailable" in error
    assert "Partial API prompt tokens:" not in error


@pytest.mark.parametrize("use_mcp", [False, True])
@pytest.mark.parametrize("failure_kind", ["max_steps", "empty_response"])
def test_cli_distinguishes_runtime_failures(
    tmp_path, monkeypatch, capsys, use_mcp, failure_kind
):
    class FakeProvider:
        def __init__(self):
            self.calls = 0
            self.last_usage = TokenUsage(100, 20, 120)

        def complete(self, messages, tools=None, tool_choice=None):
            self.calls += 1
            if failure_kind == "empty_response":
                return {"role": "assistant", "content": ""}
            name = "mcp__filesystem__list_files" if use_mcp else "list_files"
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": f"call_{self.calls}",
                    "type": "function",
                    "function": {"name": name, "arguments": "{}"},
                }],
            }

    provider = FakeProvider()
    monkeypatch.setattr(cli, "load_settings", lambda: None)
    monkeypatch.setattr(cli, "DeepSeekProvider", lambda settings: provider)
    args = ["Inspect files", "--workspace", str(tmp_path), "--max-steps", "2"]
    if use_mcp:
        args.append("--mcp")
    assert cli.main(args) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    if failure_kind == "max_steps":
        assert provider.calls == 2
        assert "Error: Agent exceeded maximum steps: 2" in captured.err
        assert "Failure type: MaxStepsExceeded" in captured.err
        assert "Partial completed tool calls: 1" in captured.err
        assert "Partial API usage coverage: 2/2 rounds" in captured.err
    else:
        assert provider.calls == 1
        assert "Error: Model returned an empty response" in captured.err
        assert "Failure type: EmptyModelResponse" in captured.err
        assert "Partial completed tool calls: 0" in captured.err
        assert "Partial API usage coverage: 1/1 rounds" in captured.err
