import json

import pytest

import devagent.cli as cli

from devagent.runtime.loop import DEFAULT_SYSTEM_PROMPT


@pytest.fixture
def environment(tmp_path):

    # prepare an isolated workspace
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    file = workspace / "calculator.py"

    file.write_text(
        "def add(a, b):\n    return a - b\n",
        encoding="utf-8",
    )

    # prepare trusted skill definitions
    skills = tmp_path / "skills"
    skills.mkdir()

    definitions = [
        (
            "code-reviewer",
            "review code",
            "REVIEW_WORKFLOW",
        ),
        (
            "bug-fixer",
            "fix bug",
            "FIX_WORKFLOW",
        ),
    ]

    for name, keyword, marker in definitions:

        folder = skills / name
        folder.mkdir()

        path = folder / "SKILL.md"

        path.write_text(
            "---\n"
            f"name: {name}\n"
            f"description: Test skill for {name}\n"
            "metadata:\n"
            f'  keywords: "{keyword}"\n'
            "---\n"
            f"# {marker}\n",
            encoding="utf-8",
        )

    return workspace, skills


def forbid_api():

    raise AssertionError(
        "The model must not be initialized"
    )


def test_cli_list_skills(
    environment,
    monkeypatch,
    capsys,
):

    workspace, skills = environment

    monkeypatch.setattr(
        cli,
        "load_settings",
        forbid_api,
    )

    result = cli.main([
        "--list-skills",
        "--skills-dir",
        str(skills),
    ])

    captured = capsys.readouterr()

    assert result == 0
    assert "code-reviewer" in captured.out
    assert "bug-fixer" in captured.out

    # listing must not expose instruction bodies
    assert "REVIEW_WORKFLOW" not in captured.out
    assert "FIX_WORKFLOW" not in captured.out


@pytest.mark.parametrize(
    "task, options, expected",
    [
        (
            "fix bug",
            ["--skill", "code-reviewer"],
            "REVIEW_WORKFLOW",
        ),
        (
            "review code",
            ["--auto-skill"],
            "REVIEW_WORKFLOW",
        ),
        (
            "Tell me a story",
            ["--auto-skill"],
            None,
        ),
        (
            "review code and fix bug",
            ["--auto-skill"],
            None,
        ),
    ],
)
def test_cli_skill_prompt(
    environment,
    monkeypatch,
    capsys,
    task,
    options,
    expected,
):

    workspace, skills = environment

    class FakeProvider:

        def complete(self, messages, tools=None, tool_choice=None):

            system = messages[0]["content"]

            # preserve the global runtime instructions
            assert system.startswith(
                DEFAULT_SYSTEM_PROMPT
            )

            if expected is None:

                assert system.startswith(DEFAULT_SYSTEM_PROMPT + "\n\nModel round 1 of ")
                assert "Active skill:" not in system

            else:

                assert expected in system
                assert "FIX_WORKFLOW" not in system

            assert messages[1]["content"] == task

            names = {
                tool["function"]["name"]
                for tool in tools
            }

            assert names == {
                "list_files",
                "read_file",
            }

            return {
                "role": "assistant",
                "content": "Task completed.",
            }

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

    result = cli.main([
        task,
        "--workspace",
        str(workspace),
        "--skills-dir",
        str(skills),
        *options,
    ])

    captured = capsys.readouterr()

    assert result == 0
    assert "Task completed." in captured.out
    assert "Tool mode: local" in captured.err

    if expected is None:

        assert "Skill: none" in captured.err

    else:

        assert "Skill: code-reviewer" in captured.err


def test_unknown_skill_rejected(
    environment,
    monkeypatch,
    capsys,
):

    workspace, skills = environment

    monkeypatch.setattr(
        cli,
        "load_settings",
        forbid_api,
    )

    result = cli.main([
        "Review code",
        "--workspace",
        str(workspace),
        "--skills-dir",
        str(skills),
        "--skill",
        "unknown-skill",
    ])

    captured = capsys.readouterr()

    assert result == 1
    assert "Unknown skill" in captured.err


def test_conflicting_skill_options():

    with pytest.raises(SystemExit) as error:

        cli.main([
            "Review code",
            "--skill",
            "code-reviewer",
            "--auto-skill",
        ])

    assert error.value.code == 2


@pytest.mark.parametrize(
    "options",
    [
        ["--skill", "code-reviewer"],
        ["--auto-skill"],
        ["--mcp"],
    ],
)
def test_advanced_mode_requires_workspace(options):

    with pytest.raises(SystemExit) as error:

        cli.main([
            "Review code",
            *options,
        ])

    assert error.value.code == 2


def test_cli_mcp_with_skill(
    environment,
    monkeypatch,
    capsys,
):

    workspace, skills = environment

    class FakeProvider:

        def __init__(self):

            self.rounds = 0

        def complete(self, messages, tools=None, tool_choice=None):

            self.rounds += 1

            assert "REVIEW_WORKFLOW" in (
                messages[0]["content"]
            )

            assert "FIX_WORKFLOW" not in (
                messages[0]["content"]
            )

            names = {
                tool["function"]["name"]
                for tool in tools
            }

            # ensure mcp mode exposes only mcp tools
            assert names == {
                "mcp__filesystem__list_files",
                "mcp__filesystem__read_file",
            }

            if self.rounds == 1:

                return {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": (
                                    "mcp__filesystem__read_file"
                                ),
                                "arguments": json.dumps({
                                    "path": "calculator.py",
                                }),
                            },
                        },
                    ],
                }

            result = json.loads(
                messages[-1]["content"]
            )

            assert result["ok"] is True

            assert "return a - b" in (
                result["data"]["content"]
            )

            assert messages[-1]["tool_call_id"] == "call_1"

            return {
                "role": "assistant",
                "content": (
                    "The add function performs subtraction."
                ),
            }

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

    result = cli.main([
        "review code",
        "--workspace",
        str(workspace),
        "--skills-dir",
        str(skills),
        "--mcp",
        "--auto-skill",
    ])

    captured = capsys.readouterr()

    assert result == 0

    assert "subtraction" in captured.out
    assert "Skill: code-reviewer" in captured.err
    assert "Tool mode: mcp" in captured.err
    assert "Model rounds: 2" in captured.err

    assert "mcp__filesystem__read_file" in (
        captured.err
    )
