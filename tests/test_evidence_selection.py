import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from devagent import cli
from devagent.context.budget import BudgetConfig, ContextBudgetManager
from devagent.context.finalization import _tool_records, build_finalization_context
from devagent.context.models import CodeChunk, RetrievalHit
from devagent.context.token_counter import Utf8TokenEstimator, count_request_tokens
from devagent.runtime.harness import ExecutionResult
from devagent.runtime.metrics import RoundMetrics
import devagent.runtime.loop as runtime_loop


HYBRID_RANGES = [
    [(1, 75), (122, 221)], [(221, 330), (76, 121)],
    [(321, 420), (182, 220)], [(221, 320), (1, 58)],
    [(320, 348), (60, 121)], [(166, 220), (270, 319)],
    [(122, 200), (318, 348)],
]


def test_hybrid_real_mcp_evidence_replay(monkeypatch, capsys):
    workspace = Path(__file__).resolve().parents[1] / "src" / "devagent"
    source_lines = (workspace / "runtime" / "loop.py").read_text(encoding="utf-8").splitlines()
    def locate(text):
        matches = [number for number, line in enumerate(source_lines, 1) if line.strip() == text]
        assert len(matches) == 1
        return matches[0]

    targets = {locate("if not tool_calls:"), locate("raise EmptyModelResponse()"),
               locate("if contains_tool_protocol(content):"), locate("raise InvalidFinalResponse()"),
               locate("return content"),
               locate("if self.steps >= self.max_steps:"),
               locate("raise MaxStepsExceeded(self.max_steps)")}
    target_range = (max(1, min(targets) - 10), max(targets) + 10)
    assert target_range[1] - target_range[0] + 1 <= 100
    ranges = HYBRID_RANGES[:-1] + [[target_range, (1, 100)]]
    captured = {}
    original = runtime_loop.build_finalization_context

    def capture(messages, initial_context, budget):
        before = deepcopy(messages)
        result = original(messages, initial_context, budget)
        assert messages == before
        captured.update(history=before, context=initial_context, result=result)
        return result

    monkeypatch.setattr(runtime_loop, "build_finalization_context", capture)

    class FakeEmbedding:
        def embed_documents(self, texts):
            return np.ones((len(texts), 4), dtype=np.float32)

        def embed_query(self, text):
            return np.ones(4, dtype=np.float32)

    import devagent.context.embeddings as embeddings
    monkeypatch.setattr(embeddings, "E5EmbeddingProvider", FakeEmbedding)

    class FakeProvider:
        def __init__(self):
            self.requests = []

        def complete(self, messages, tools=None, tool_choice=None):
            self.requests.append((deepcopy(messages), deepcopy(tools), tool_choice))
            number = len(self.requests)
            if number <= 7:
                calls = [{
                    "id": f"{number}_{index}", "type": "function", "function": {
                        "name": "mcp__filesystem__read_file",
                        "arguments": json.dumps({"path": "runtime/loop.py", "start_line": start, "end_line": end}),
                    },
                } for index, (start, end) in enumerate(ranges[number - 1])]
                return {"role": "assistant", "content": None, "tool_calls": calls}
            return {"role": "assistant", "content": "Evidence reviewed."}

    provider = FakeProvider()
    monkeypatch.setattr(cli, "load_settings", lambda: None)
    monkeypatch.setattr(cli, "DeepSeekProvider", lambda settings: provider)
    assert cli.main([
        "Explain how DevAgent limits model execution rounds. Cite relevant file paths and line numbers.",
        "--workspace", str(workspace), "--mcp", "--retrieval", "hybrid", "--token-budget", "12000",
    ]) == 0
    output = capsys.readouterr()
    history = captured["history"]
    raw_results = [json.loads(m["content"]) for m in history if m.get("role") == "tool"]
    assert len(raw_results) == 14 and all(r["ok"] for r in raw_results)
    assert all("content" in r["data"] and "[requested:" in r["data"]["content"] for r in raw_results)
    previous_request = provider.requests[-2][0]
    assert any('"compacted":true' in m.get("content", "") for m in previous_request if m.get("role") == "tool")
    records = _tool_records(history[2:])
    extracted = {line["line"] for record in records if record.get("path") == "runtime/loop.py" for line in record["lines"]}
    final, tools, choice = provider.requests[-1]
    assert [m["role"] for m in final] == ["system", "user"] and tools is None and choice is None
    assert count_request_tokens(final, [], Utf8TokenEstimator()) <= 9952
    selected_records = json.loads(final[1]["content"].split("\n", 3)[-1])
    selected = {number for record in selected_records if record.get("path") == "runtime/loop.py" for number in range(record["start_line"], record["end_line"] + 1)}
    print("extracted count", len(extracted), "selected count", len(selected), "selected targets", sorted(selected & targets), "omitted", captured["result"].omitted)
    print("selected ranges", sorted((r["start_line"], r["end_line"]) for r in selected_records if r.get("path") == "runtime/loop.py"))
    print("diagnostics", captured["result"].summary().candidates, captured["result"].selected, captured["result"].omitted, captured["result"].duplicates, captured["result"].selected_tokens, captured["result"].input_tokens)
    assert "=== Finalization Evidence Diagnostics ===" in output.err
    assert "Candidate evidence:" in output.err and "Final estimated input tokens:" in output.err
    assert "raise MaxStepsExceeded(self.max_steps)" not in output.err
    for record in selected_records:
        if "start_line" in record:
            assert len(record["content"].split("\n")) == record["end_line"] - record["start_line"] + 1
            if record.get("path") == "runtime/loop.py":
                actual_lines = (workspace / "runtime" / "loop.py").read_text(encoding="utf-8").splitlines()
                assert record["content"].split("\n") == actual_lines[record["start_line"] - 1:record["end_line"]]
    assert targets <= extracted
    assert targets <= selected


def _add_read(history, index, path, start, end, content, ok=True, mcp=False):
    name = "mcp__filesystem__read_file" if mcp else "read_file"
    call = {"id": str(index), "type": "function", "function": {
        "name": name, "arguments": json.dumps({"path": path, "start_line": start, "end_line": end}),
    }}
    history.append({"role": "assistant", "content": None, "tool_calls": [call]})
    data = {"content": content} if mcp else content
    history.append({"role": "tool", "tool_call_id": str(index), "content": json.dumps({"ok": ok, "data": data})})


def _evidence(result):
    return json.loads(result.messages[1]["content"].split("\n", 3)[-1])


def test_overlap_conflicts_actual_ranges_and_failure_are_distinct():
    history = [{"role": "system", "content": "safe"}, {"role": "user", "content": "inspect code"}]
    first = "[requested: 1-99; returned: 1-3; truncated: true; next_start_line: None]\n1: one\n2: two\n3: three"
    second = "[requested: 2-4; returned: 2-4; truncated: false; next_start_line: None]\n2: two\n3: three\n4: four"
    _add_read(history, 1, "a.py", 1, 99, first)
    _add_read(history, 2, "a.py", 2, 4, second, mcp=True)
    _add_read(history, 3, "a.py", 2, 4, second, mcp=True)
    _add_read(history, 4, "b.py", 2, 2, "2: another")
    _add_read(history, 5, "a.py", 3, 3, "3: changed")
    _add_read(history, 6, "a.py", 5, 5, "5: must_not_appear", ok=False)
    original = deepcopy(history)
    result = build_finalization_context(history, None, ContextBudgetManager())
    assert history == original
    evidence = _evidence(result)
    lines = [(record["path"], n, text, record.get("conflict", False))
             for record in evidence if "path" in record
             for n, text in enumerate(record["content"].split("\n"), record["start_line"])]
    assert [(path, n, text) for path, n, text, _ in lines].count(("a.py", 2, "two")) == 1
    assert ("a.py", 1, "one", False) in lines and ("a.py", 4, "four", False) in lines
    assert ("b.py", 2, "another", False) in lines
    assert ("a.py", 3, "three", True) in lines and ("a.py", 3, "changed", True) in lines
    assert not any(text == "must_not_appear" for _, _, text, _ in lines)
    assert all(record["end_line"] - record["start_line"] + 1 == len(record["content"].split("\n")) for record in evidence if "path" in record)
    assert result.duplicates > 0
    assert any(item.reason == "duplicate" for item in result.diagnostics)
    assert all(item.end_line is None or item.end_line <= 4 for item in result.diagnostics)
    assert "conflict" in result.messages[0]["content"]


@pytest.mark.parametrize("path,task,source", [
    ("calculator.py", "review arithmetic", "def add(a, b):\n    return a - b"),
    ("candidate.md", "match candidate skills", "# Candidate\nPython and testing"),
])
def test_source_and_career_documents_remain_available(path, task, source):
    history = [{"role": "system", "content": "safe"}, {"role": "user", "content": task}]
    call = {"id": "1", "function": {"name": "read_file", "arguments": json.dumps({"path": path})}}
    history += [{"role": "assistant", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "1", "content": json.dumps({"ok": True, "data": source})}]
    result = build_finalization_context(history, None, ContextBudgetManager())
    evidence = _evidence(result)
    assert any(record.get("path") == path and record["content"] == source and record["source"] == "tool" for record in evidence)


def test_diagnostics_do_not_print_content_or_sensitive_paths(capsys):
    history = [{"role": "system", "content": "safe"}, {"role": "user", "content": "inspect"}]
    _add_read(history, 1, "passwords.txt", 1, 1, "1: SECRET_MARKER")
    final = build_finalization_context(history, None, ContextBudgetManager())
    metric = RoundMetrics(1, 100, 100, 0, finalization_diagnostics=final.summary())
    cli.print_tool_diagnostics(ExecutionResult("", 1, [], round_metrics=(metric,)))
    text = capsys.readouterr().err
    assert "=== Finalization Evidence Diagnostics ===" in text
    assert "path: [unavailable]" in text
    assert "SECRET_MARKER" not in text and "passwords.txt" not in text


def test_retrieval_and_tool_evidence_retain_distinct_new_lines():
    history = [{"role": "system", "content": "safe"}, {"role": "user", "content": "inspect code"}]
    _add_read(history, 1, "a.py", 2, 3, "2: two\n3: three")
    budget = ContextBudgetManager()
    hit = RetrievalHit(CodeChunk("a.py", "part", "function", 1, 2, "one\ntwo"), 1.0)
    packed = budget.pack(history[:2], [], [hit])
    result = build_finalization_context(history, packed, budget)
    evidence = _evidence(result)
    assert any(record.get("source") == "retrieval" and record.get("start_line") == 1 and record["content"] == "one" for record in evidence)
    assert any(record.get("source") == "tool" and record.get("start_line") == 2 and record["content"] == "two\nthree" for record in evidence)
    assert result.duplicates >= 1


def test_inconsistent_actual_range_is_not_invented():
    history = [{"role": "system", "content": "safe"}, {"role": "user", "content": "inspect"}]
    _add_read(history, 1, "a.py", 1, 99,
              "[requested: 1-99; returned: 1-3; truncated: true; next_start_line: 4]\n1: one\n2: two")
    result = build_finalization_context(history, None, ContextBudgetManager())
    assert not any(record.get("path") == "a.py" for record in _evidence(result))


@pytest.mark.parametrize("path,action", [
    ("inventory.py", "return inventory_limit_result"),
    ("service.py", "raise InventoryLimitError()"),
])
def test_selected_control_flow_retains_preceding_condition_under_pressure(path, action):
    history = [{"role": "system", "content": "safe"},
               {"role": "user", "content": f"Explain inventory limits and {action.split()[0]} behavior"}]
    source = (["def inventory_limit(items):"]
              + [f"    note_{number} = 0" for number in range(1, 11)]
              + ["    if not items:", f"        {action}"]
              + [f"    unrelated_{number} = 0" for number in range(14, 25)])
    numbered = "\n".join(f"{number}: {line}" for number, line in enumerate(source, 1))
    _add_read(history, 1, path, 1, len(source), numbered)
    _add_read(history, 2, "other.md", 1, 2,
              "1: # inventory notes\n2: This text concerns other things.")
    original = deepcopy(history)
    budget = ContextBudgetManager(BudgetConfig(total_tokens=2778, reserved_output_tokens=2048))

    result = build_finalization_context(history, None, budget)

    assert history == original
    assert result.input_tokens <= budget.config.input_limit
    records = [record for record in _evidence(result) if record.get("path") == path]
    selected_lines = {record["start_line"] + offset: text
                      for record in records
                      for offset, text in enumerate(record["content"].split("\n"))}
    assert selected_lines[12] == "    if not items:"
    assert selected_lines[13] == f"        {action}"
    assert result.omitted > 0


def test_relevant_document_remains_preferred_with_unrelated_code_and_tight_budget(capsys):
    history = [{"role": "system", "content": "safe"},
               {"role": "user", "content": "Assess candidate Python testing skills"}]
    _add_read(history, 1, "candidate.md", 1, 2,
              "1: # Candidate skills\n2: Python and testing experience")
    source = (["def arithmetic():"]
              + [f"    amount_{number} = {number}" for number in range(1, 12)]
              + ["    return 1"])
    numbered = "\n".join(f"{number}: {line}" for number, line in enumerate(source, 1))
    _add_read(history, 2, "math.py", 1, len(source), numbered)
    original = deepcopy(history)
    budget = ContextBudgetManager(BudgetConfig(total_tokens=2508, reserved_output_tokens=2048))

    result = build_finalization_context(history, None, budget)

    assert history == original
    assert result.input_tokens <= budget.config.input_limit
    assert result.omitted > 0
    evidence = _evidence(result)
    assert any(record.get("path") == "candidate.md"
               and record["content"] == "# Candidate skills\nPython and testing experience"
               for record in evidence)
    metric = RoundMetrics(1, 100, 100, 0, finalization_diagnostics=result.summary())
    cli.print_tool_diagnostics(ExecutionResult("", 1, [], round_metrics=(metric,)))
    assert "Python and testing experience" not in capsys.readouterr().err


def test_control_flow_evidence_does_not_merge_across_gaps_or_conflicts():
    history = [{"role": "system", "content": "safe"},
               {"role": "user", "content": "Explain gate conditions and return behavior"}]
    _add_read(history, 1, "gate.py", 12, 12, "12:     if not allowed:")
    _add_read(history, 2, "gate.py", 14, 14, "14:         return denied")
    _add_read(history, 3, "gate.py", 12, 12, "12:     if not permitted:")
    original = deepcopy(history)

    result = build_finalization_context(history, None, ContextBudgetManager())

    assert history == original
    records = [record for record in _evidence(result) if record.get("path") == "gate.py"]
    assert {(record["start_line"], record["end_line"], record["content"],
             record.get("conflict", False)) for record in records} == {
                 (12, 12, "    if not allowed:", True),
                 (12, 12, "    if not permitted:", True),
                 (14, 14, "        return denied", False),
             }


def test_control_flow_evidence_keeps_retrieval_and_tool_sources_distinct():
    history = [{"role": "system", "content": "safe"},
               {"role": "user", "content": "Explain gate conditions and return behavior"}]
    _add_read(history, 1, "gate.py", 13, 13, "13:         return denied")
    original = deepcopy(history)
    budget = ContextBudgetManager()
    hit = RetrievalHit(CodeChunk("gate.py", "gate", "function", 12, 12,
                                 "    if not allowed:"), 1.0)
    packed = budget.pack(history[:2], [], [hit])

    result = build_finalization_context(history, packed, budget)

    assert history == original
    records = [record for record in _evidence(result) if record.get("path") == "gate.py"]
    assert {(record["source"], record["start_line"], record["end_line"], record["content"])
            for record in records} == {
                ("retrieval", 12, 12, "    if not allowed:"),
                ("tool", 13, 13, "        return denied"),
            }
