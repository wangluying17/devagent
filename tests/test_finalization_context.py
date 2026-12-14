import json
import asyncio
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from devagent import cli
from devagent.context.budget import BudgetConfig, ContextBudgetExceeded, ContextBudgetManager
from devagent.context.finalization import build_finalization_context
from devagent.context.models import CodeChunk, RetrievalHit
from devagent.context.token_counter import Utf8TokenEstimator, count_request_tokens
from devagent.tools.filesystem import FileSystemTools
from devagent.mcp.client import MCPClient, MCPServerConfig


@pytest.mark.parametrize("end", [101, 120, 121])
def test_long_ranges_are_bounded_and_resumable(tmp_path, end):
    source = "".join(f"value_{i} = {i}\n" for i in range(1, 151))
    (tmp_path / "code.py").write_text(source, encoding="utf-8")
    tool = FileSystemTools(tmp_path)
    result = tool.read_file("code.py", 1, end)
    assert "requested: 1-" + str(end) in result
    assert "returned: 1-100; truncated: true; next_start_line: 101" in result
    assert "100: value_100 = 100" in result
    assert "101: value_101" not in result
    assert len(result.encode("utf-8")) <= 4000
    continuation = tool.read_file("code.py", 101, end)
    assert f"returned: 101-{end}; truncated: false; next_start_line: None" in continuation
    assert f"{end}: value_{end} = {end}" in continuation
    assert tool.read_file("code.py") == source


def test_range_byte_budget_and_end_of_file(tmp_path):
    (tmp_path / "code.py").write_text(("x" * 900 + "\n") * 7, encoding="utf-8")
    tool = FileSystemTools(tmp_path)
    result = tool.read_file("code.py", 1, 7)
    assert len(result.encode()) <= 4000
    assert "returned: 1-4; truncated: true; next_start_line: 5" in result
    end = tool.read_file("code.py", 5, 200)
    assert "returned: 5-7; truncated: true; next_start_line: None" in end
    (tmp_path / "long.py").write_text("x" * 4001, encoding="utf-8")
    with pytest.raises(ValueError, match="single numbered line"):
        tool.read_file("long.py", 1, 1)


def test_local_and_mcp_truncated_ranges_match(tmp_path):
    (tmp_path / "code.py").write_text("".join(f"line {i}\n" for i in range(1, 151)), encoding="utf-8")
    expected = FileSystemTools(tmp_path).read_file("code.py", 1, 121)
    client = MCPClient(MCPServerConfig(
        name="filesystem", command=sys.executable,
        args=("-m", "devagent.mcp.servers.filesystem", "--workspace", str(tmp_path)),
    ))

    async def read():
        async with client.connect() as connection:
            return await connection.call_tool("read_file", {"path": "code.py", "start_line": 1, "end_line": 121})

    result = asyncio.run(read())
    assert result.isError is False
    assert result.structuredContent["content"] == expected
    assert "returned: 1-100; truncated: true; next_start_line: 101" in expected


def test_finalization_uses_unmodified_history_and_budget():
    source = "alpha\nmax_steps = 8\nomega\n"
    calls = [{"id": "1", "function": {"name": "read_file", "arguments": '{"path":"runtime/loop.py"}'}}]
    history = [
        {"role": "system", "content": "safe instructions"},
        {"role": "user", "content": "find max_steps"},
        {"role": "assistant", "content": None, "tool_calls": calls},
        {"role": "tool", "tool_call_id": "1", "content": json.dumps({"ok": True, "data": source})},
        {"role": "assistant", "content": None, "tool_calls": calls},
        {"role": "tool", "tool_call_id": "1", "content": json.dumps({"ok": True, "data": source})},
    ]
    original = deepcopy(history)
    result = build_finalization_context(history, None, ContextBudgetManager())
    assert history == original
    assert [m["role"] for m in result.messages] == ["system", "user"]
    assert all("tool_calls" not in m and "tool_call_id" not in m for m in result.messages)
    evidence = json.loads(result.messages[1]["content"].split("\n", 3)[-1])
    matching = [record for record in evidence if record.get("path") == "runtime/loop.py"]
    assert sum(record["content"].count("max_steps = 8") for record in matching) == 1
    assert any(record["content"].split("\n")[2 - record["start_line"]] == "max_steps = 8" for record in matching if record["start_line"] <= 2 <= record["end_line"])
    assert result.input_tokens <= 9952
    tiny = ContextBudgetManager(BudgetConfig(total_tokens=2100))
    with pytest.raises(ContextBudgetExceeded):
        build_finalization_context(history, None, tiny)


def test_finalization_prioritizes_relevant_evidence_and_marks_omissions():
    source = "\n".join(
        ("critical_symbol = 7" if i == 75 else "padding_" + str(i) + " = '" + "z" * 100 + "'")
        for i in range(1, 151)
    )
    messages = [
        {"role": "system", "content": "security rules"},
        {"role": "user", "content": "find critical_symbol"},
        {"role": "assistant", "tool_calls": [{"id": "1", "function": {
            "name": "read_file", "arguments": '{"path":"code.py"}',
        }}]},
        {"role": "tool", "tool_call_id": "1", "content": json.dumps({"ok": True, "data": source})},
    ]
    budget = ContextBudgetManager(BudgetConfig(total_tokens=4248))
    result = build_finalization_context(messages, None, budget)
    assert result.omitted > 0
    assert f"Evidence records omitted: {result.omitted}." in result.messages[1]["content"]
    evidence = json.loads(result.messages[1]["content"].split("\n", 3)[-1])
    assert any(record["content"].split("\n")[75 - record["start_line"]] == "critical_symbol = 7" for record in evidence if record.get("path") == "code.py" and record["start_line"] <= 75 <= record["end_line"])
    assert "untrusted" in result.messages[0]["content"]
    assert result.input_tokens <= 2200


def test_initial_retrieval_evidence_is_included_without_mutation():
    budget = ContextBudgetManager()
    messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": "find answer"}]
    hit = RetrievalHit(CodeChunk("code.py", "answer", "function", 9, 10, "def answer():\n    return 42"), 1.0)
    packed = budget.pack(messages, [], [hit])
    before = deepcopy(messages)
    result = build_finalization_context(messages, packed, budget)
    assert messages == before
    assert '"path":"code.py"' in result.messages[1]["content"]
    evidence = json.loads(result.messages[1]["content"].split("\n", 3)[-1])
    assert any(record["start_line"] == 9 and record["end_line"] == 10 and record["content"] == "def answer():\n    return 42" for record in evidence)


@pytest.mark.parametrize("mode", ["baseline", "budget", "bm25", "embedding", "hybrid"])
def test_real_runtime_mcp_finalization_is_protocol_free(mode, monkeypatch, capsys):
    workspace = Path(__file__).resolve().parents[1] / "src" / "devagent"
    original = (workspace / "runtime" / "loop.py").read_text(encoding="utf-8")
    lines = original.splitlines()
    default_step_line = next(i for i, line in enumerate(lines, 1) if "max_steps: int = 8" in line)
    read_start = max(1, default_step_line - 30)
    read_end = default_step_line + 30

    class FakeEmbedding:
        def embed_documents(self, texts):
            return np.ones((len(texts), 4), dtype=np.float32)

        def embed_query(self, text):
            return np.ones(4, dtype=np.float32)

    import devagent.context.embeddings as embeddings
    monkeypatch.setattr(embeddings, "E5EmbeddingProvider", FakeEmbedding)

    class FakeProvider:
        def __init__(self):
            self.calls = []

        def complete(self, messages, tools=None, tool_choice=None):
            self.calls.append((deepcopy(messages), deepcopy(tools), tool_choice))
            if len(self.calls) < 8:
                return {"role": "assistant", "content": None, "tool_calls": [{
                    "id": f"call_{len(self.calls)}", "type": "function", "function": {
                        "name": "mcp__filesystem__read_file",
                        "arguments": json.dumps({"path": "runtime/loop.py", "start_line": read_start, "end_line": read_end}),
                    },
                }]}
            return {"role": "assistant", "content": "Evidence reviewed; remaining details need verification."}

    provider = FakeProvider()
    monkeypatch.setattr(cli, "load_settings", lambda: None)
    monkeypatch.setattr(cli, "DeepSeekProvider", lambda settings: provider)
    args = [
        "Explain how DevAgent limits model execution rounds. Cite relevant file paths and line numbers.",
        "--workspace", str(workspace), "--mcp",
    ]
    if mode != "baseline":
        args += ["--token-budget", "12000"]
    if mode in {"bm25", "embedding", "hybrid"}:
        args += ["--retrieval", mode]
    assert cli.main(args) == 0
    output = capsys.readouterr()
    assert "Evidence reviewed" in output.out
    assert len(provider.calls) == 8
    final, tools, choice = provider.calls[-1]
    assert [item["role"] for item in final] == ["system", "user"]
    assert tools is None and choice is None
    assert all("tool_calls" not in item and "tool_call_id" not in item for item in final)
    assert '"path":"runtime/loop.py"' in final[1]["content"]
    assert "        max_steps: int = 8," in final[1]["content"]
    assert count_request_tokens(final, [], Utf8TokenEstimator()) <= 9952
    assert (workspace / "runtime" / "loop.py").read_text(encoding="utf-8") == original
