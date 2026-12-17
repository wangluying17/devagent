
"""Tests for agent specifications and registry."""

import pytest
from pydantic import ValidationError

from devagent.orchestration import (
    AgentRole,
    AgentSpec,
    TaskType,
    AgentRegistry,
    AgentNotFoundError,
    DuplicateAgentError,
    create_default_registry,
)


def make_spec(**updates):
    values = {
        "agent_id": "planner",
        "role": AgentRole.PLANNER,
        "description": "test planner",
        "instructions": "create an execution plan",
        "allowed_tools": (
            "list_files",
            "read_file",
        ),
        "supported_task_types": (
            TaskType.PLAN,
        ),
        "max_steps": 4,
        "token_budget": 12000,
    }

    values.update(updates)

    return AgentSpec(**values)


def test_agent_spec():
    spec = make_spec()

    assert spec.agent_id == "planner"
    assert spec.role is AgentRole.PLANNER
    assert spec.max_steps == 4
    assert spec.token_budget == 12000


def test_supported_task_types():
    spec = make_spec()

    assert spec.supports(TaskType.PLAN)
    assert not spec.supports(TaskType.CODE)


def test_immutable_spec():
    spec = make_spec()

    with pytest.raises(ValidationError):
        spec.max_steps = 100


def test_immutable_tool_collection():
    spec = make_spec()

    assert isinstance(spec.allowed_tools, tuple)
    assert isinstance(
        spec.supported_task_types,
        tuple,
    )


def test_json_roundtrip():
    original = make_spec()

    restored = AgentSpec.model_validate_json(
        original.model_dump_json()
    )

    assert restored == original


@pytest.mark.parametrize(
    "updates",
    [
        pytest.param(
            {"agent_id": ""},
            id="empty_id",
        ),
        pytest.param(
            {"agent_id": "../planner"},
            id="invalid_id",
        ),
        pytest.param(
            {"agent_id": "a" * 65},
            id="oversized_id",
        ),
        pytest.param(
            {"role": "unknown"},
            id="unknown_role",
        ),
        pytest.param(
            {"description": "   "},
            id="empty_description",
        ),
        pytest.param(
            {"instructions": "   "},
            id="empty_instructions",
        ),
        pytest.param(
            {"max_steps": 0},
            id="zero_steps",
        ),
        pytest.param(
            {"max_steps": -1},
            id="negative_steps",
        ),
        pytest.param(
            {"max_steps": True},
            id="boolean_steps",
        ),
        pytest.param(
            {"max_steps": 1.5},
            id="float_steps",
        ),
        pytest.param(
            {"max_steps": "4"},
            id="string_steps",
        ),
        pytest.param(
            {"token_budget": 0},
            id="zero_budget",
        ),
        pytest.param(
            {"token_budget": -1},
            id="negative_budget",
        ),
        pytest.param(
            {"token_budget": False},
            id="boolean_budget",
        ),
        pytest.param(
            {"allowed_tools": ("*",)},
            id="wildcard_tool",
        ),
        pytest.param(
            {"allowed_tools": ("../tool",)},
            id="invalid_tool_name",
        ),
        pytest.param(
            {
                "allowed_tools": (
                    "read_file",
                    "read_file",
                ),
            },
            id="duplicate_tools",
        ),
        pytest.param(
            {"supported_task_types": ()},
            id="no_task_types",
        ),
        pytest.param(
            {
                "supported_task_types": (
                    TaskType.PLAN,
                    TaskType.PLAN,
                ),
            },
            id="duplicate_task_types",
        ),
        pytest.param(
            {"supported_task_types": ("unknown",)},
            id="unknown_task_type",
        ),
        pytest.param(
            {"unexpected_field": True},
            id="extra_field",
        ),
    ],
)
def test_invalid_agent_spec(updates):
    with pytest.raises(ValidationError):
        make_spec(**updates)


def test_empty_tool_allowlist_is_valid():
    spec = make_spec(allowed_tools=())

    assert spec.allowed_tools == ()


def test_empty_registry():
    registry = AgentRegistry()

    assert len(registry) == 0
    assert registry.list_agents() == ()


def test_register_and_get():
    registry = AgentRegistry()
    spec = make_spec()

    registry.register(spec)

    assert len(registry) == 1
    assert registry.get("planner") == spec
    assert "planner" in registry


def test_duplicate_registration():
    registry = AgentRegistry()

    registry.register(make_spec())

    with pytest.raises(DuplicateAgentError):
        registry.register(
            make_spec(description="replacement")
        )

    assert len(registry) == 1

    assert (
        registry.get("planner").description
        == "test planner"
    )


def test_missing_agent():
    registry = AgentRegistry()

    with pytest.raises(AgentNotFoundError):
        registry.get("missing")


def test_invalid_registration_type():
    registry = AgentRegistry()

    with pytest.raises(TypeError):
        registry.register({"agent_id": "planner"})


def test_registry_revalidates_spec():
    registry = AgentRegistry()

    invalid = make_spec().model_copy(
        update={"max_steps": 0}
    )

    with pytest.raises(ValidationError):
        registry.register(invalid)

    assert len(registry) == 0


def test_deterministic_order():
    registry = AgentRegistry()

    registry.register(
        make_spec(agent_id="z-agent")
    )

    registry.register(
        make_spec(agent_id="a-agent")
    )

    assert tuple(
        spec.agent_id
        for spec in registry.list_agents()
    ) == (
        "a-agent",
        "z-agent",
    )


def test_default_registry():
    registry = create_default_registry()

    assert len(registry) == 4

    assert {
        spec.role
        for spec in registry.list_agents()
    } == set(AgentRole)


@pytest.mark.parametrize(
    "role,task_type",
    [
        (AgentRole.PLANNER, TaskType.PLAN),
        (AgentRole.CODER, TaskType.CODE),
        (AgentRole.REVIEWER, TaskType.REVIEW),
        (AgentRole.TESTER, TaskType.TEST),
    ],
)
def test_role_and_task_filtering(
    role,
    task_type,
):
    registry = create_default_registry()

    agents = registry.list_agents(
        role=role,
        task_type=task_type,
    )

    assert len(agents) == 1
    assert agents[0].role == role
    assert agents[0].supports(task_type)


def test_role_only_filter():
    registry = create_default_registry()

    agents = registry.list_agents(
        role=AgentRole.CODER,
    )

    assert len(agents) == 1
    assert agents[0].agent_id == "coder"


def test_task_only_filter():
    registry = create_default_registry()

    agents = registry.list_agents(
        task_type=TaskType.REVIEW,
    )

    assert len(agents) == 1
    assert agents[0].agent_id == "reviewer"


def test_combined_filter_no_match():
    registry = create_default_registry()

    assert registry.list_agents(
        role=AgentRole.PLANNER,
        task_type=TaskType.REVIEW,
    ) == ()


def test_default_agents_cannot_share_registry_mutations():
    first = create_default_registry()
    second = create_default_registry()

    first.register(
        make_spec(agent_id="extra-planner")
    )

    assert len(first) == 5
    assert len(second) == 4


def test_effective_tools():
    registry = AgentRegistry()
    registry.register(make_spec())

    tools = registry.effective_tools(
        "planner",
        workflow_tools=(
            "list_files",
            "read_file",
        ),
        runtime_tools=(
            "read_file",
        ),
    )

    assert tools == ("read_file",)


def test_workflow_cannot_expand_role_permissions():
    registry = create_default_registry()

    tools = registry.effective_tools(
        "coder",
        workflow_tools=(
            "read_file",
            "apply_patch",
            "shell",
        ),
        runtime_tools=(
            "read_file",
            "apply_patch",
            "shell",
        ),
    )

    assert tools == ("read_file",)


def test_runtime_can_restrict_workflow():
    registry = create_default_registry()

    assert registry.effective_tools(
        "coder",
        workflow_tools=("read_file",),
        runtime_tools=(),
    ) == ()


def test_workflow_can_restrict_runtime():
    registry = create_default_registry()

    assert registry.effective_tools(
        "tester",
        workflow_tools=(),
        runtime_tools=("read_file",),
    ) == ()


def test_effective_tools_preserve_order():
    registry = AgentRegistry()
    registry.register(make_spec())

    assert registry.effective_tools(
        "planner",
        workflow_tools=(
            "read_file",
            "list_files",
            "read_file",
        ),
        runtime_tools=(
            "read_file",
            "list_files",
        ),
    ) == (
        "list_files",
        "read_file",
    )


def test_exact_tool_name_matching():
    registry = create_default_registry()

    assert registry.effective_tools(
        "planner",
        workflow_tools=("read_file",),
        runtime_tools=(
            "mcp__filesystem__read_file",
        ),
    ) == ()


@pytest.mark.parametrize(
    "allowlist",
    [
        pytest.param(
            "read_file",
            id="single_string",
        ),
        pytest.param(
            b"read_file",
            id="bytes",
        ),
        pytest.param(
            ("",),
            id="empty_name",
        ),
        pytest.param(
            (123,),
            id="non_string_name",
        ),
    ],
)
def test_invalid_effective_allowlist(allowlist):
    registry = create_default_registry()

    with pytest.raises(ValueError):
        registry.effective_tools(
            "planner",
            workflow_tools=allowlist,
            runtime_tools=("read_file",),
        )


def test_default_roles_have_no_privileged_tools():
    registry = create_default_registry()

    privileged = {
        "apply_patch",
        "write_file",
        "run_tests",
        "shell",
        "execute_command",
    }

    for spec in registry.list_agents():
        assert not (
            privileged & set(spec.allowed_tools)
        )
