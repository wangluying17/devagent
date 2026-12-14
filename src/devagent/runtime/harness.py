import sys
from devagent.context.engine import (
    ContextEngine,
    ContextInfo,
)
from uuid import UUID

from devagent.runtime.persistence import (
    PersistenceOptions,
)
from devagent.runtime.metrics import RoundMetrics
from devagent.runtime.diagnostics import ToolDiagnostic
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

    context_info: ContextInfo | None = None

    round_metrics: tuple[RoundMetrics, ...] = ()
    tool_diagnostics: tuple[ToolDiagnostic, ...] = ()
    run_id: UUID | None = None
    session_id: UUID | None = None


class ExecutionFailure(RuntimeError):

    def __init__(self, cause: Exception, result: ExecutionResult):
        self.cause = cause
        self.result = result
        super().__init__(type(cause).__name__)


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
    context_engine: ContextEngine | None = None,
    persistence: PersistenceOptions | None = None,
) -> ExecutionResult:

    agent = Agent(
        provider=provider,
        registry=registry,
        max_steps=max_steps,
        system_prompt=system_prompt,
        context_engine=context_engine,
    )

    def snapshot(answer: str = "") -> ExecutionResult:
        return ExecutionResult(
            answer=answer,
            steps=agent.steps,
            tool_history=list(agent.tool_history),
            context_info=agent.context_info,
            round_metrics=tuple(agent.round_metrics),
            tool_diagnostics=tuple(
                agent.tool_diagnostics
            ),
            run_id=getattr(agent, "run_id", None),
            session_id=getattr(
                agent,
                "session_id",
                None,
            ),
        )

    try:
        answer = agent.run(
            task,
            persistence=persistence,
        )

    except Exception as error:
        raise ExecutionFailure(
            error,
            snapshot(),
        ) from error

    return snapshot(answer)


async def run_mcp_agent(
    provider: ModelProvider,
    workspace: str | Path,
    task: str,
    max_steps: int,
    system_prompt: str,
    context_engine: ContextEngine | None = None,
    persistence: PersistenceOptions | None = None,
) -> ExecutionResult:

    workspace = Path(workspace).resolve()

    if persistence is not None:
        if persistence.tool_mode != "mcp":
            raise ValueError(
                "MCP persistence requires MCP tool mode"
            )

        if (
            Path(persistence.workspace).resolve()
            != workspace
        ):
            raise ValueError(
                "MCP workspace mismatch"
            )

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

    registry = UnifiedToolRegistry(
        ToolRegistry()
    )

    async with client.connect() as connection:

        await registry.add_connection(
            connection,
            allowed_tools={
                "list_files",
                "read_file",
            },
        )

        # create the SQLite connection inside the execution worker
        return await to_thread.run_sync(
            run_local_agent,
            provider,
            registry,
            task,
            max_steps,
            system_prompt,
            context_engine,
            persistence,
        )