import json

from devagent import cli
from devagent.runtime.diagnostics import collect_tool_diagnostic


def test_diagnostics_redact_untrusted_values_and_count_duplicates():
    counts = {}
    result = json.dumps({"ok": True, "data": "private source"})
    first = collect_tool_diagnostic(1, "read_file", '{"path":"code.py", "start_line":2}', result, counts)
    second = collect_tool_diagnostic(2, "read_file", '{"start_line":2,"path":"code.py"}', result, counts)
    assert (first.path, first.start_line, first.duplicate_count, first.status) == ("code.py", 2, 0, "ok")
    assert second.duplicate_count == 1
    assert first.result_bytes == len(result.encode("utf-8"))
    for path in ("../other.py", "/root/a.py", ".env", "secret.txt", "foo\nbar.py", "a" * 201,
                 "sk-" + "a" * 20 + ".py", "x" * 45 + ".py"):
        item = collect_tool_diagnostic(1, "read_file", json.dumps({"path": path}), result, counts)
        assert item.path is None
    item = collect_tool_diagnostic(1, "secret-unknown-name", '{"path":"code.py"}', 'not json', counts)
    assert item.name == "[other tool]"
    assert item.path is None and item.status == "unknown"


def test_failed_task_prints_safe_round_diagnostics(tmp_path, monkeypatch, capsys):
    (tmp_path / "code.py").write_text("PRIVATE_SOURCE_MARKER\n", encoding="utf-8")
    class Provider:
        def __init__(self):
            self.calls = 0

        def complete(self, messages, tools=None, tool_choice=None):
            self.calls += 1
            if self.calls == 1:
                return {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "code.py"})}},
                    {"id": "2", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "code.py"})}},
                ]}
            return {"role": "assistant", "content": ""}

    monkeypatch.setattr(cli, "load_settings", lambda: None)
    monkeypatch.setattr(cli, "DeepSeekProvider", lambda settings: Provider())
    assert cli.main(["inspect", "--workspace", str(tmp_path), "--max-steps", "3"]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert "Partial completed tool calls: 2" in output.err
    assert "Model round: 1; compacted results: 0; evicted chunks: 0" in output.err
    assert "Model round: 2; compacted results: 0; evicted chunks: 0" in output.err
    assert "Tool: read_file; path: code.py" in output.err
    assert "status: ok" in output.err and "duplicate requests: 1" in output.err
    assert "PRIVATE_SOURCE_MARKER" not in output.err
