from devagent.cli import main


def test_cli_without_task(capsys):
    # run the cli without arguments
    main([])

    # capture terminal output
    captured = capsys.readouterr()

    assert "DevAgent is ready." in captured.out


def test_cli_with_task(capsys):
    # run the cli with a task
    main(["Fix the login bug"])

    # capture terminal output
    captured = capsys.readouterr()

    assert "Task received: Fix the login bug" in captured.out

def test_cli_help(capsys):

    import pytest
    from devagent.cli import main

    with pytest.raises(SystemExit) as error:
        main(["--help"])

    assert error.value.code == 0

    captured = capsys.readouterr()

    assert "--workspace" in captured.out
    assert "--max-steps" in captured.out


def test_cli_invalid_workspace(capsys, tmp_path):

    from devagent.cli import main

    missing_path = tmp_path / "missing"

    result = main([
        "Inspect code",
        "--workspace",
        str(missing_path),
    ])

    captured = capsys.readouterr()

    assert result == 1
    assert "Workspace does not exist" in captured.err


def test_cli_invalid_max_steps(capsys):

    from devagent.cli import main

    result = main([
        "Inspect code",
        "--max-steps",
        "0",
    ])

    captured = capsys.readouterr()

    assert result == 1
    assert "max_steps must be greater than zero" in captured.err


def test_cli_empty_task(capsys):

    from devagent.cli import main

    result = main(["   "])

    captured = capsys.readouterr()

    assert result == 1
    assert "Task cannot be empty" in captured.err


def test_cli_agent_execution(monkeypatch, capsys, tmp_path):

    import devagent.cli as cli

    # prepare a temporary workspace
    file = tmp_path / "calculator.py"

    file.write_text(
        "def add(a, b):\n    return a - b\n",
        encoding="utf-8",
    )

    # define deterministic model responses
    class FakeProvider:

        def __init__(self):
            self.rounds = 0

        def complete(self, messages, tools=None, tool_choice=None):

            self.rounds += 1

            if self.rounds == 1:
                return {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "calculator.py"}',
                            },
                        }
                    ],
                }

            return {
                "role": "assistant",
                "content": "The add function performs subtraction.",
            }

    # replace external dependencies
    monkeypatch.setattr(
        cli,
        "load_settings",
        lambda: None,
    )

    monkeypatch.setattr(
        cli,
        "DeepSeekProvider",
        lambda settings: FakeProvider(),
    )

    # execute the real cli and agent runtime
    result = cli.main([
        "Find bugs",
        "--workspace",
        str(tmp_path),
    ])

    captured = capsys.readouterr()

    assert result == 0

    assert "subtraction" in captured.out
    assert "Model rounds: 2" in captured.err
    assert "read_file" in captured.err
