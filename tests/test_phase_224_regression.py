import json

import pytest

from devagent import cli
from devagent.runtime.loop import contains_tool_protocol
from devagent.runtime.metrics import TokenUsage


DSML_RESPONSE = '''<｜｜DSML｜｜ calls>
<｜｜DSML｜｜ invoke name="mcp__filesystem__read_file">
<｜｜DSML｜｜ parameter name="end_line" string="false">399</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ parameter name="path" string="true">runtime/loop.py</｜｜DSML｜｜ parameter>
<｜｜DSML｜｜ parameter name="start_line" string="false">300</｜｜DSML｜｜ parameter>
</｜｜DSML｜｜ invoke>
</｜｜DSML｜｜ calls>'''


@pytest.mark.parametrize("text", [DSML_RESPONSE, DSML_RESPONSE.replace("｜", "|")])
def test_full_dsml_response_unicode_variants(text):
    assert contains_tool_protocol(text)


def test_actual_dsml_response_rejected_by_cli(tmp_path, monkeypatch, capsys):
    (tmp_path / "code.py").write_text("value = 1\n", encoding="utf-8")

    class Provider:
        last_usage = TokenUsage(100, 20, 120)

        def __init__(self):
            self.calls = 0

        def complete(self, messages, tools=None, tool_choice=None):
            self.calls += 1
            if self.calls == 1:
                return {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_1", "type": "function", "function": {
                        "name": "read_file", "arguments": json.dumps({"path": "code.py"}),
                    },
                }]}
            return {"role": "assistant", "content": DSML_RESPONSE}

    provider = Provider()
    monkeypatch.setattr(cli, "load_settings", lambda: None)
    monkeypatch.setattr(cli, "DeepSeekProvider", lambda settings: provider)
    assert cli.main(["Review code", "--workspace", str(tmp_path), "--max-steps", "2"]) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert "Failure type: InvalidFinalResponse" in captured.err
    assert "Partial completed model rounds: 2" in captured.err
    assert "Partial completed tool calls: 1" in captured.err
    assert "Tool: read_file; path: code.py" in captured.err
    assert DSML_RESPONSE not in captured.err
    assert provider.calls == 2
