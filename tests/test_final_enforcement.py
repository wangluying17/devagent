from copy import deepcopy

import pytest

from devagent.context.budget import BudgetConfig, ContextBudgetManager
from devagent.context.engine import ContextEngine
from devagent.context.models import CodeChunk, RetrievalHit
from devagent.context.token_counter import Utf8TokenEstimator, count_request_tokens
from devagent.runtime.loop import Agent, EmptyModelResponse, InvalidFinalResponse, MaxStepsExceeded
from devagent.runtime.errors import ProviderResponseError
from devagent.runtime.metrics import TokenUsage
from devagent import cli
import json


class Registry:
    def __init__(self):
        self.executed = []

    def schemas(self):
        return [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]

    def execute(self, name, arguments):
        self.executed.append((name, arguments))
        return '{"ok": true, "data": "evidence"}'


class Provider:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def complete(self, messages, tools=None, tool_choice=None):
        self.requests.append((deepcopy(messages), deepcopy(tools), tool_choice))
        return deepcopy(next(self.responses))


def tool_call(index):
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": f"call_{index}", "type": "function",
        "function": {"name": "read_file", "arguments": "{}"},
    }]}


@pytest.mark.parametrize("with_context", [False, True])
def test_final_round_uses_dynamic_prompt_and_disables_tools(with_context):
    provider = Provider([tool_call(1), tool_call(2), {"role": "assistant", "content": "partial answer"}])
    registry = Registry()
    engine = ContextEngine() if with_context else None
    agent = Agent(provider, registry, max_steps=3, system_prompt="base", context_engine=engine)
    assert agent.run("task") == "partial answer"
    assert len(registry.executed) == 2
    for index, (messages, tools, choice) in enumerate(provider.requests, 1):
        if index < 3:
            assert messages[0]["content"].count("Model round") == 1
            assert f"Model round {index} of 3" in messages[0]["content"]
            assert messages[1] == {"role": "user", "content": "task"}
            assert tools == registry.schemas()
            assert choice == "auto"
        else:
            assert [message["role"] for message in messages] == ["system", "user"]
            assert messages[1]["content"].startswith("task\n\n")
            assert tools is None and choice is None
        assert agent.round_metrics[index - 1].estimated_input_tokens == count_request_tokens(
            messages, tools or [], Utf8TokenEstimator()
        )
    final = provider.requests[-1][0]
    assert "final model round" in final[0]["content"]
    assert "unresolved" in final[0]["content"]
    assert "Do not invent" in final[0]["content"]
    assert all("tool_call_id" not in message and "tool_calls" not in message for message in final)


@pytest.mark.parametrize("content, error", [(None, MaxStepsExceeded), ("", EmptyModelResponse)])
def test_last_round_never_executes_tools(content, error):
    response = tool_call(1) if content is None else {"role": "assistant", "content": content}
    provider = Provider([response])
    registry = Registry()
    with pytest.raises(error):
        Agent(provider, registry, max_steps=1).run("task")
    assert provider.requests[0][1] is None
    assert provider.requests[0][2] is None
    assert not registry.executed


def test_early_answer_retains_tools():
    provider = Provider([{"role": "assistant", "content": "done"}])
    assert Agent(provider, Registry(), max_steps=8).run("task") == "done"
    assert provider.requests[0][1]


@pytest.mark.parametrize("separator", ["|", "｜"])
def test_dsml_tool_markup_is_rejected(separator):
    markup = f'<{separator}DSML{separator}invoke name="read_file">'
    provider = Provider([{"role": "assistant", "content": markup}])
    registry = Registry()
    with pytest.raises(InvalidFinalResponse):
        Agent(provider, registry, max_steps=1).run("task")
    assert not registry.executed


def test_natural_language_dsml_is_allowed():
    provider = Provider([{"role": "assistant", "content": "DSML is a protocol."}])
    assert Agent(provider, Registry(), max_steps=1).run("task") == "DSML is a protocol."


def test_invalid_response_keeps_partial_metrics_and_diagnostics(tmp_path, monkeypatch, capsys):
    (tmp_path / "code.py").write_text("data\n", encoding="utf-8")
    first = tool_call(1)
    first["tool_calls"][0]["function"]["arguments"] = json.dumps({"path": "code.py"})
    provider = Provider([first, {"role": "assistant", "content": "<｜DSML｜function_calls>"}])
    monkeypatch.setattr(cli, "load_settings", lambda: None)
    monkeypatch.setattr(cli, "DeepSeekProvider", lambda settings: provider)
    assert cli.main(["task", "--workspace", str(tmp_path), "--max-steps", "2"]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert "Failure type: InvalidFinalResponse" in output.err
    assert "Partial completed model rounds: 2" in output.err
    assert "Partial completed tool calls: 1" in output.err
    assert "Tool: read_file; path: code.py" in output.err
    assert "<｜DSML｜" not in output.err


@pytest.mark.parametrize("received", [True, False])
def test_provider_error_counts_only_received_response(received):
    class FailingProvider:
        last_usage = None

        def complete(self, messages, tools=None, tool_choice=None):
            if received:
                self.last_usage = TokenUsage(100, 20, 120)
                raise ProviderResponseError("invalid response")
            raise ConnectionError("network unavailable")

    agent = Agent(FailingProvider(), Registry())
    with pytest.raises(ProviderResponseError if received else ConnectionError):
        agent.run("task")
    assert agent.steps == 1
    assert len(agent.round_metrics) == int(received)
    if received:
        assert agent.round_metrics[0].usage == TokenUsage(100, 20, 120)


@pytest.mark.parametrize("force_eviction", [False, True])
def test_fit_round_uses_current_system_with_and_without_eviction(force_eviction):
    budget = ContextBudgetManager(BudgetConfig(total_tokens=3848))
    engine = ContextEngine(budget=budget)
    base = [{"role": "system", "content": "initial"}, {"role": "user", "content": "task"}]
    hit = RetrievalHit(CodeChunk("a.py", "f", "function", 1, 1, "x" * 2400), 1.0)
    packed = budget.pack(base, [], [hit])
    messages = [{"role": "system", "content": "current"}, base[1]]
    if force_eviction:
        messages += [tool_call(1), {"role": "tool", "tool_call_id": "call_1", "content": "y" * 1800}]
    original = deepcopy(messages)
    result, evicted, saved = engine.fit_round(messages, [], packed)
    assert result.messages[0]["content"] == "current"
    assert evicted == (1 if force_eviction else 0)
    assert (saved > 0) == force_eviction
    assert messages == original


@pytest.mark.parametrize("use_mcp", [False, True])
@pytest.mark.parametrize("budget_enabled", [False, True])
def test_final_round_cli_with_real_filesystem(
    tmp_path, monkeypatch, capsys, use_mcp, budget_enabled
):
    (tmp_path / "code.py").write_text("value = 1\n", encoding="utf-8")
    name = "mcp__filesystem__read_file" if use_mcp else "read_file"
    call = tool_call(1)
    call["tool_calls"][0]["function"] = {
        "name": name, "arguments": json.dumps({"path": "code.py"})
    }
    provider = Provider([call, {"role": "assistant", "content": "Evidence reviewed."}])
    monkeypatch.setattr(cli, "load_settings", lambda: None)
    monkeypatch.setattr(cli, "DeepSeekProvider", lambda settings: provider)
    args = ["Inspect", "--workspace", str(tmp_path), "--max-steps", "2"]
    if use_mcp:
        args.append("--mcp")
    if budget_enabled:
        args += ["--token-budget", "12000"]
    assert cli.main(args) == 0
    captured = capsys.readouterr()
    assert "Evidence reviewed." in captured.out
    assert "status: ok" in captured.err
    assert provider.requests[0][1]
    assert provider.requests[1][1] is None
    assert provider.requests[1][2] is None
    final = provider.requests[1][0]
    assert [message["role"] for message in final] == ["system", "user"]
    assert '"path":"code.py"' in final[1]["content"]
    assert '"start_line":1,"end_line":1,"content":"value = 1"' in final[1]["content"]
    assert count_request_tokens(final, [], Utf8TokenEstimator()) <= 9952
