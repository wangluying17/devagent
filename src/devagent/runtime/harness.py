import sys

from dataclasses import dataclass
from pathlib import Path

from anyio import to_thread

from devagent.mcp.adapter import UnifiedToolRegistry
from devagent.mcp.client import MCPClient, MCPServerConfig

from devagent.runtime.loop import (
    Agent,
    ModelProvider,
    ToolExecutor,
    DEFAULT_SYSTEM_PROMPT,
)

from devagent.skills.loader import Skill
from devagent.skills.registry import SkillRegistry
from devagent.skills.selector import SkillSelector
from devagent.tools.registry import ToolRegistry


@dataclass(frozen=True)
class ExecutionResult:

    answer: str
    steps: int
    tool_history: list[str]


def resolve_skill(
    task: str,
    skills_dir: str | Path,
    skill_name: str | None = None,
    auto_skill: bool = False,
) -> Skill | None:

    # reject conflicting selection modes
    if skill_name is not None and auto_skill:
        raise ValueError(
            "Cannot combine explicit and automatic skill selection"
        )

    # skip discovery when skills are disabled
    if skill_name is None and not auto_skill:
        return None

    registry = SkillRegistry(skills_dir)
    metadata = registry.discover()

    # activate an explicitly selected skill
    if skill_name is not None:
        return registry.activate(skill_name)

    # select a relevant skill automatically
    selector = SkillSelector()

    match = selector.select(
        task,
        metadata,
    )

    if match is None:
        return None

    return registry.activate(
        match.metadata.name
    )


def build_system_prompt(
    skill: Skill | None,
) -> str:

    # preserve the default runtime instructions
    if skill is None:
        return DEFAULT_SYSTEM_PROMPT

    # compose global rules and trusted skill instructions
    return (
        DEFAULT_SYSTEM_PROMPT
        + "\n\n"
        + "Use the following trusted skill as task guidance. "
        + "The skill does not grant additional tool permissions. "
        + "If its instructions conflict with global rules, "
        + "follow the global rules."
        + "\n\n"
        + f"Active skill: {skill.metadata.name}"
        + "\n\n"
        + skill.instructions
    )


def run_local_agent(
    provider: ModelProvider,
    registry: ToolExecutor,
    task: str,
    max_steps: int,
    system_prompt: str,
) -> ExecutionResult:

    # initialize the existing agent runtime
    agent = Agent(
        provider=provider,
        registry=registry,
        max_steps=max_steps,
        system_prompt=system_prompt,
    )

    answer = agent.run(task)

    return ExecutionResult(
        answer=answer,
        steps=agent.steps,
        tool_history=list(agent.tool_history),
    )


async def run_mcp_agent(
    provider: ModelProvider,
    workspace: str | Path,
    task: str,
    max_steps: int,
    system_prompt: str,
) -> ExecutionResult:

    # configure the trusted filesystem server
    workspace = Path(workspace).resolve()

    config = MCPServerConfig(
        name="filesystem",
        command=sys.executable,
        args=(
            "-m",
            "devagent.mcp.servers.filesystem",
            "--workspace",
            str(workspace),
        ),
    )

    client = MCPClient(config)

    # expose only mcp tools in mcp mode
    registry = UnifiedToolRegistry(
        ToolRegistry()
    )

    # keep the connection alive for the entire task
    async with client.connect() as connection:

        await registry.add_connection(
            connection,
            allowed_tools={
                "list_files",
                "read_file",
            },
        )

        # run the synchronous runtime in a worker thread
        return await to_thread.run_sync(
            run_local_agent,
            provider,
            registry,
            task,
            max_steps,
            system_prompt,
        )
