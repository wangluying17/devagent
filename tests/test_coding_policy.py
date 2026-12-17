import json

from copy import deepcopy

import pytest

from devagent.coding.application import (
    run_coding_analysis,
)

from devagent.coding.models import (
    Capability,
    CodingMode,
    CodingTask,
    PolicyDecision,
)

from devagent.coding.policy import CodingPolicy
from devagent.coding.registry import PolicyToolRegistry


def make_schema(name):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": "synthetic tool",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    }


class FakeRegistry:
    def __init__(self):
        self.calls = []

        self.tool_schemas = [
            make_schema("read_file"),
            make_schema("list_files"),
            make_schema("apply_patch"),
            make_schema("run_tests"),
            make_schema("shell"),
        ]

    def schemas(self):
        return self.tool_schemas

    def execute(self, name, arguments):
        self.calls.append(
            (name, arguments)
        )

        return json.dumps({
            "ok": True,
            "data": "synthetic result",
        })


# coding task validation


def test_task_normalizes_workspace(tmp_path):
    task = CodingTask(
        objective="  inspect repository  ",
        workspace=tmp_path,
    )

    assert task.workspace == tmp_path.resolve()
    assert task.objective == "inspect repository"
    assert task.mode is CodingMode.ANALYZE
    assert task.max_steps == 8


@pytest.mark.parametrize(
    "objective",
    ["", "   ", None],
)
def test_invalid_task_objective(
    tmp_path,
    objective,
):
    with pytest.raises(ValueError):
        CodingTask(
            objective=objective,
            workspace=tmp_path,
        )


@pytest.mark.parametrize(
    "max_steps",
    [0, -1, True, 33, "8"],
)
def test_invalid_task_budget(
    tmp_path,
    max_steps,
):
    with pytest.raises(ValueError):
        CodingTask(
            objective="inspect repository",
            workspace=tmp_path,
            max_steps=max_steps,
        )


def test_invalid_task_mode(tmp_path):
    with pytest.raises(TypeError):
        CodingTask(
            objective="inspect repository",
            workspace=tmp_path,
            mode="analyze",
        )


def test_missing_workspace(tmp_path):
    with pytest.raises(ValueError):
        CodingTask(
            objective="inspect repository",
            workspace=tmp_path / "missing",
        )


def test_workspace_must_be_directory(tmp_path):
    source = tmp_path / "main.py"
    source.write_text(
        "value = 1\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        CodingTask(
            objective="inspect repository",
            workspace=source,
        )


def test_workspace_symlink_rejected(tmp_path):
    root = tmp_path / "actual"
    root.mkdir()

    link = tmp_path / "linked"
    link.symlink_to(
        root,
        target_is_directory=True,
    )

    with pytest.raises(ValueError):
        CodingTask(
            objective="inspect repository",
            workspace=link,
        )


# capability policy


@pytest.mark.parametrize(
    ("mode", "patch", "tests"),
    [
        (
            CodingMode.ANALYZE,
            PolicyDecision.DENY,
            PolicyDecision.DENY,
        ),
        (
            CodingMode.PATCH,
            PolicyDecision.REQUIRE_APPROVAL,
            PolicyDecision.DENY,
        ),
        (
            CodingMode.REPAIR,
            PolicyDecision.REQUIRE_APPROVAL,
            PolicyDecision.REQUIRE_APPROVAL,
        ),
    ],
)
def test_coding_mode_policy(
    mode,
    patch,
    tests,
):
    policy = CodingPolicy(mode)

    assert policy.decide(
        "read_file"
    ).allowed

    assert (
        policy.decide("apply_patch").decision
        is patch
    )

    assert (
        policy.decide("run_tests").decision
        is tests
    )

    assert (
        policy.decide("shell").decision
        is PolicyDecision.DENY
    )


@pytest.mark.parametrize(
    "name",
    [
        "read_file",
        "list_files",
        "mcp__filesystem__read_file",
        "mcp__filesystem__list_files",
    ],
)
def test_read_capabilities(name):
    policy = CodingPolicy()

    result = policy.decide(name)

    assert result.allowed

    assert (
        result.capability
        is Capability.READ_WORKSPACE
    )


@pytest.mark.parametrize(
    "name",
    [
        "shell",
        "mcp__unknown__read_file",
        "",
        None,
    ],
)
def test_unknown_tools_are_denied(name):
    policy = CodingPolicy(
        CodingMode.REPAIR
    )

    result = policy.decide(name)

    assert not result.allowed
    assert not result.requires_approval

    assert (
        result.decision
        is PolicyDecision.DENY
    )


# registry enforcement


@pytest.mark.parametrize(
    "mode",
    list(CodingMode),
)
def test_registry_exposes_only_allowed_tools(
    mode,
):
    underlying = FakeRegistry()

    registry = PolicyToolRegistry(
        underlying,
        CodingPolicy(mode),
    )

    names = [
        schema["function"]["name"]
        for schema in registry.schemas()
    ]

    assert names == [
        "read_file",
        "list_files",
    ]

    assert underlying.calls == []


@pytest.mark.parametrize(
    "name",
    [
        "apply_patch",
        "run_tests",
        "shell",
        "mcp__unknown__read_file",
    ],
)
def test_registry_blocks_direct_tool_calls(
    name,
):
    underlying = FakeRegistry()

    registry = PolicyToolRegistry(
        underlying,
        CodingPolicy(CodingMode.REPAIR),
    )

    result = json.loads(
        registry.execute(name, "{}")
    )

    assert result["ok"] is False

    assert (
        result["error"]
        == "tool_policy_denied"
    )

    # a rejected request must never reach the underlying tool
    assert underlying.calls == []


def test_registry_rejects_unexposed_tool():
    underlying = FakeRegistry()

    registry = PolicyToolRegistry(
        underlying,
        CodingPolicy(),
    )

    result = json.loads(
        registry.execute(
            "mcp__filesystem__read_file",
            "{}",
        )
    )

    assert result["ok"] is False

    assert result["reason"] == (
        "tool_not_exposed"
    )

    assert underlying.calls == []


def test_registry_forwards_allowed_call():
    underlying = FakeRegistry()

    registry = PolicyToolRegistry(
        underlying,
        CodingPolicy(),
    )

    arguments = json.dumps({
        "path": "main.py",
    })

    result = json.loads(
        registry.execute(
            "read_file",
            arguments,
        )
    )

    assert result["ok"] is True

    assert underlying.calls == [
        ("read_file", arguments),
    ]


def test_registry_schema_snapshot_is_isolated():
    underlying = FakeRegistry()

    registry = PolicyToolRegistry(
        underlying,
        CodingPolicy(),
    )

    exported = registry.schemas()

    exported[0]["function"]["name"] = "shell"

    underlying.tool_schemas[0][
        "function"
    ]["name"] = "apply_patch"

    names = [
        schema["function"]["name"]
        for schema in registry.schemas()
    ]

    assert names == [
        "read_file",
        "list_files",
    ]


@pytest.mark.parametrize(
    "schemas",
    [
        [
            make_schema("read_file"),
            make_schema("read_file"),
        ],
        [
            {"type": "invalid"},
        ],
        [
            {
                "type": "function",
                "function": {},
            },
        ],
    ],
)
def test_registry_rejects_invalid_schemas(
    schemas,
):
    underlying = FakeRegistry()
    underlying.tool_schemas = schemas

    with pytest.raises(ValueError):
        PolicyToolRegistry(
            underlying,
            CodingPolicy(),
        )


# application integration


@pytest.mark.parametrize(
    "mode",
    [
        CodingMode.PATCH,
        CodingMode.REPAIR,
    ],
)
def test_unimplemented_modes_are_not_executed(
    tmp_path,
    mode,
):
    task = CodingTask(
        objective="modify repository",
        workspace=tmp_path,
        mode=mode,
    )

    with pytest.raises(
        ValueError,
        match="only analyze mode",
    ):
        run_coding_analysis(
            None,
            task,
        )


class FakeProvider:
    model = "test-model"

    def __init__(self):
        self.calls = []
        self.last_usage = None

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

        if len(self.calls) == 1:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "read-main",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({
                                "path": "main.py",
                            }),
                        },
                    },
                ],
            }

        assert messages[-1]["role"] == "tool"

        result = json.loads(
            messages[-1]["content"]
        )

        assert result["ok"] is True

        assert "value = 1" in json.dumps(
            result["data"]
        )

        return {
            "role": "assistant",
            "content": (
                "main.py defines value = 1."
            ),
        }


def test_coding_application_integration(
    tmp_path,
):
    source = tmp_path / "main.py"

    original = "value = 1\n"

    source.write_text(
        original,
        encoding="utf-8",
    )

    task = CodingTask(
        objective="explain main.py",
        workspace=tmp_path,
        max_steps=4,
    )

    provider = FakeProvider()

    result = run_coding_analysis(
        provider,
        task,
    )

    assert result.answer == (
        "main.py defines value = 1."
    )

    assert result.steps == 2

    assert result.tool_history == [
        "read_file",
    ]

    assert len(provider.calls) == 2

    assert source.read_text(
        encoding="utf-8"
    ) == original

    exposed_names = {
        schema["function"]["name"]
        for schema in provider.calls[0]["tools"]
    }

    assert exposed_names == {
        "read_file",
        "list_files",
    }