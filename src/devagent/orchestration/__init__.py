
"""Multi-agent orchestration primitives."""

from devagent.orchestration.models import (
    AgentRole,
    AgentSpec,
    TaskType,
)

from devagent.orchestration.registry import (
    AgentRegistry,
    AgentRegistryError,
    AgentNotFoundError,
    DuplicateAgentError,
    create_default_registry,
)

from devagent.orchestration.tasks import (
    TaskSpec,
    WorkflowPlan,
)

from devagent.orchestration.graph import (
    GraphError,
    TaskGraph,
)

from devagent.orchestration.planner import (
    PlanError,
    validate_plan,
    parse_plan,
    build_coding_plan,
)

from devagent.orchestration.state import (
    TaskStatus,
    WorkflowStatus,
    ExecutionOutcome,
    TaskDiagnostic,
    TaskTransitionError,
    TaskExecutionResult,
    TaskState,
    transition_task,
)

from devagent.orchestration.engine import (
    DependencyOutput,
    TaskRequest,
    TaskExecutor,
    TaskTransition,
    WorkflowResult,
    WorkflowEngine,
)


__all__ = [
    "AgentRole",
    "AgentSpec",
    "TaskType",
    "AgentRegistry",
    "AgentRegistryError",
    "AgentNotFoundError",
    "DuplicateAgentError",
    "create_default_registry",
    "TaskSpec",
    "WorkflowPlan",
    "GraphError",
    "TaskGraph",
    "PlanError",
    "validate_plan",
    "parse_plan",
    "build_coding_plan",
    "TaskStatus",
    "WorkflowStatus",
    "ExecutionOutcome",
    "TaskDiagnostic",
    "TaskTransitionError",
    "TaskExecutionResult",
    "TaskState",
    "transition_task",
    "DependencyOutput",
    "TaskRequest",
    "TaskExecutor",
    "TaskTransition",
    "WorkflowResult",
    "WorkflowEngine",
]


from devagent.orchestration.messages import (
    AgentMessage,
    MessageBus,
    MessageBusError,
    MessageType,
    TaskResultPayload,
)

__all__ += [
    "AgentMessage",
    "MessageBus",
    "MessageBusError",
    "MessageType",
    "TaskResultPayload",
]


from devagent.orchestration.artifacts import (
    ArtifactKind,
    ArtifactRef,
    ArtifactStore,
    ArtifactStoreError,
)

from devagent.orchestration.task_context import (
    ArtifactEvidence,
    TaskContext,
    build_task_context,
)

__all__ += [
    "ArtifactKind",
    "ArtifactRef",
    "ArtifactStore",
    "ArtifactStoreError",
    "ArtifactEvidence",
    "TaskContext",
    "build_task_context",
]


from devagent.orchestration.coding_executor import (
    RoleMeter,
    RoleCall,
)

from devagent.orchestration.coding_workflow import (
    MultiAgentPatchProposer,
    MultiAgentRepairResult,
    ProposalAttempt,
    build_proposal_plan,
    repair_facts,
    run_multi_agent_repair,
)

__all__ += [
    "RoleMeter",
    "RoleCall",
    "MultiAgentPatchProposer",
    "MultiAgentRepairResult",
    "ProposalAttempt",
    "build_proposal_plan",
    "repair_facts",
    "run_multi_agent_repair",
]

from devagent.orchestration.budget import (
    ModelCallBudget,
    ModelCallBudgetExceeded,
)

from devagent.orchestration.parallel import (
    ParallelWorkflowEngine,
    ParallelWorkflowResult,
)

__all__ += [
    "ModelCallBudget",
    "ModelCallBudgetExceeded",
    "ParallelWorkflowEngine",
    "ParallelWorkflowResult",
]
