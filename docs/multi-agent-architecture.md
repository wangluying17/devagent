# Multi-Agent and Workflow Architecture

## 1. Overview

DevAgent currently provides a single-agent runtime with
tool execution, context management, persistent execution
state, checkpointing, controlled code modification,
sandboxed testing, and human-in-the-loop approval.

Phase 6 extends this foundation with multi-agent
collaboration and workflow orchestration.

The goal is to coordinate specialized agents while
preserving the safety guarantees and execution controls
of the existing runtime.

Existing single-agent execution remains supported.

## 2. Design Goals

- support specialized agent roles
- separate task planning from task execution
- represent task dependencies as a directed acyclic graph
- support structured inter-agent communication
- maintain isolated agent execution contexts
- share explicitly selected task artifacts
- enforce workflow-level execution budgets
- provide deterministic scheduling where possible
- preserve human approval requirements
- support persistent workflow inspection
- evaluate multi-agent performance against a single-agent baseline

## 3. Non-Goals

Phase 6 does not attempt to provide:

- unrestricted autonomous shell execution
- unlimited recursive agent creation
- arbitrary agent-to-agent tool delegation
- automatic approval of privileged operations
- distributed agent execution across machines
- concurrent writes to the same workspace
- exactly-once guarantees for external operations

These capabilities require additional safety,
coordination, and operational guarantees.

## 4. High-Level Architecture

The proposed architecture consists of:

    User Task
        |
        v
    Workflow Orchestrator
        |
        +-- Agent Registry
        +-- Task Planner
        +-- DAG Scheduler
        +-- Workflow Budget
        +-- Message Bus
        +-- Artifact Store
        +-- Workflow State
        |
        v
    Agent Runtime
        |
        +-- Context Engine
        +-- Provider
        +-- MCP / Tools
        +-- Skills
        +-- Execution Store
        +-- Approval System
        +-- Docker Sandbox

The orchestrator coordinates agents but does not
replace the existing agent runtime.

Each agent invocation has an explicit role,
task input, tool policy, execution budget,
and structured result.

## 5. Agent Roles

### 5.1 Planner

Responsibilities:

- understand the original user request
- identify required subtasks
- define task dependencies
- specify acceptance criteria
- generate a structured execution plan

The planner cannot directly apply code changes
or authorize privileged operations.

### 5.2 Coder

Responsibilities:

- inspect relevant source files
- analyze implementation requirements
- generate structured source proposals
- produce candidate patches

A code proposal is untrusted data until it
passes validation.

Workspace modification must use the existing
approved patch execution path.

### 5.3 Reviewer

Responsibilities:

- inspect candidate changes
- identify correctness and security issues
- evaluate acceptance criteria
- provide structured review feedback

A reviewer cannot grant human approval.

### 5.4 Tester

Responsibilities:

- identify relevant test cases
- request controlled test execution
- analyze structured test reports
- report regression results

Execution must use approved sandbox operations.

Independent holdout tests remain unavailable
to the proposal-generating agent during evaluation.

## 6. Agent Registry

The agent registry maintains explicitly
registered agent specifications.

An agent specification includes:

- agent identifier
- role
- description
- instructions
- allowed tools
- maximum model rounds
- context budget
- supported task types

Duplicate agent identifiers are rejected.

Agents cannot dynamically grant themselves
additional tools or permissions.

The effective tool policy is the intersection of
the workflow policy, role policy, and runtime policy.

## 7. Workflow Task Model

Each workflow task contains:

- task identifier
- assigned agent role
- task description
- dependencies
- acceptance criteria
- execution status
- attempt count
- maximum attempts
- input artifact references
- output artifact references
- execution run reference

Task identifiers must be unique within a workflow.

All dependencies must reference existing tasks.

Self-dependencies and cyclic dependencies
must be rejected before execution.

## 8. Task Lifecycle

Proposed task states:

    PENDING
        |
        v
      READY
        |
        v
      RUNNING
        |
        +--> COMPLETED
        +--> FAILED
        +--> WAITING_APPROVAL
        +--> INTERRUPTED

    WAITING_APPROVAL
        |
        +--> RUNNING
        +--> CANCELLED
        +--> FAILED
        +--> INTERRUPTED

    PENDING / READY
        |
        +--> BLOCKED
        +--> CANCELLED

A task becomes READY only after its dependencies
have completed successfully.

A failed dependency prevents dependent tasks
from becoming READY.

COMPLETED, FAILED, BLOCKED, and CANCELLED
are terminal task states.

An interrupted task cannot resume automatically
without recovery validation.

Retries must be explicitly classified and bounded.
A retry creates a new execution attempt without
overwriting the previous attempt history.

Uncertain external operations must not be
blindly retried.

## 9. Workflow Engine

The workflow engine operates on a directed
acyclic graph of tasks.

Initial scheduling is sequential and deterministic.

Execution algorithm:

1. validate workflow structure
2. identify tasks with satisfied dependencies
3. select a ready task deterministically
4. reserve execution budget
5. resolve the assigned agent
6. construct the task-specific context
7. execute the agent through the existing runtime
8. validate and persist the result
9. update task status
10. evaluate newly available tasks
11. stop when the workflow reaches a terminal state

The engine must detect workflows that cannot
make further progress.

Waiting for approval or reconciliation is a
non-terminal suspension, not a successful result.

Independent branches may continue according
to an explicit failure policy.

## 10. Agent Communication

Agents exchange structured messages rather than
sharing unrestricted conversation histories.

A message includes:

- message identifier
- workflow identifier
- sender agent identifier
- recipient agent identifier
- task identifier
- message type
- creation timestamp
- artifact references
- validated payload

Initial message types:

- TASK_ASSIGNMENT
- TASK_RESULT
- REVIEW_FEEDBACK
- EXECUTION_FAILURE
- ARTIFACT_AVAILABLE

Messages are treated as untrusted data.

Receiving a message cannot change the recipient's
system instructions, authorization, or tool policy.

Message processing must be bounded.

Recursive delegation is not supported initially.

## 11. Shared Memory and Artifacts

Each agent maintains an isolated execution context.

Shared information is passed through explicitly
selected artifacts.

Artifact types may include:

- task plans
- source references
- candidate patches
- review reports
- public test reports
- task summaries

An artifact includes provenance and an identifier
for the producing execution attempt.

Workspace and source fingerprints are recorded
when required for integrity validation.

Shared artifacts must not overwrite the original
user request or system-level instructions.

Cross-task memory is opt-in and subject to
privacy, relevance, and context budget controls.

Secrets and authentication materials must not
be persisted or intentionally propagated.

## 12. Global Execution Budgets

Multi-agent execution introduces additional
resource consumption.

The workflow must enforce global limits for:

- number of tasks
- total model rounds
- total execution attempts
- tool calls
- estimated input tokens
- elapsed execution time
- concurrent tasks

Agent-level context budgets remain independent
of workflow-level cumulative usage limits.

Budget reservations must be made before dispatch.

Parallel workers must not independently spend
the same remaining budget.

Actual provider token usage must be distinguished
from estimated token usage.

Missing provider usage remains unknown.

Strict monetary cost guarantees are not provided
unless the provider offers enforceable limits.

## 13. Persistence and Recovery

Workflow persistence should build on the existing
execution state infrastructure where appropriate.

Workflow-level records may include:

- workflow identity
- validated task graph
- task status
- agent execution references
- artifact references
- budget consumption
- pending approvals
- execution events

Workflow state is separate from individual
agent run state.

An agent run being recoverable does not imply
that the entire workflow is safe to resume.

Resume requires validation of dependencies,
ownership, workspace identity, configuration,
artifacts, and unresolved external operations.

No operation may be automatically repeated
when its outcome is uncertain.

The exact database schema and migration strategy
will be determined before persistence integration.

## 14. Multi-Agent Coding Workflow

The initial coding workflow is:

    PLAN
        |
        v
    PROPOSE
        |
        v
    REVIEW
        |
        v
    REQUEST PATCH APPROVAL
        |
        v
    APPLY APPROVED PATCH
        |
        v
    REQUEST TEST APPROVAL
        |
        v
    RUN REGRESSION TESTS
        |
        v
    FINAL RESULT

Baseline tests are required when the workflow
claims to have repaired a reproduced defect.

Review rejection or test failure may trigger
a bounded new proposal attempt.

Repeated attempts are recorded separately.

External operations are executed only through
the existing authorization and sandbox controls.

Approval must be bound to the concrete operation
and current workspace state.

A successful patch application does not establish
that a task has been correctly repaired.

Verified repair requires appropriate test evidence.

## 15. Concurrency Model

Parallel execution is introduced after
sequential scheduling is validated.

Only dependency-independent tasks with compatible
resource access may execute concurrently.

Initial concurrency is limited to read-only
analysis and isolated proposal generation.

Workspace modifications require exclusive
coordination and fresh approval validation.

SQLite connection ownership and transaction
requirements must be respected.

External operations must not be performed
inside database write transactions.

A timeout or cancelled future does not prove
that an external operation has terminated.

Concurrency must respect global budget
reservations and cancellation boundaries.

## 16. Evaluation Strategy

Compare single-agent and multi-agent execution
using equivalent task fixtures and settings.

Record:

- task completion rate
- verified repair rate
- public test pass rate
- independent holdout pass rate
- detected regression rate
- model rounds
- tool calls
- actual API tokens
- estimated input tokens
- execution latency
- approval latency
- orchestration overhead
- workflow failure reasons

Use matched task and trial pairs.

Failed and denied operations must remain
visible in the evaluation results.

Missing token usage must not be replaced with zero.

Separate offline scripted experiments from
live model experiments.

Multi-agent execution is not assumed to be
more accurate or more efficient.

Report both improvements and regressions.

## 17. Proposed Package Layout

    src/devagent/
        orchestration/
            __init__.py
            models.py
            registry.py
            planner.py
            graph.py
            scheduler.py
            messages.py
            artifacts.py
            budget.py
            engine.py

Existing runtime, memory, coding, and context
packages remain reusable.

This layout is provisional and may evolve
as implementation requirements become clearer.

## 18. Implementation Roadmap

### Phase 6.1
Multi-agent architecture design.

### Phase 6.2
Agent domain models and registry.

### Phase 6.3
Task planning and dependency graph validation.

### Phase 6.4
Sequential workflow engine and task lifecycle.

### Phase 6.5
Structured agent communication.

### Phase 6.6
Shared artifacts and isolated execution context.

### Phase 6.7
Multi-agent coding workflow integration.

### Phase 6.8
Bounded parallel execution.

### Phase 6.9
Single-agent versus multi-agent evaluation.

### Phase 6.10
CLI integration, documentation, and release.

## 19. Current Implementation Status

Phase 6.1 established the proposed multi-agent
architecture.

Phase 6.2 implements independent agent role models,
immutable agent specifications, deterministic agent
registration and lookup, default agent configurations,
and explicit tool allowlist intersection.

The built-in registry provides four specialized roles:

- planner
- coder
- reviewer
- tester

Default agent configurations expose only read-only
tool candidates.

Agent registration does not instantiate a provider,
invoke a model, execute tools, or authorize
workspace modification.

The effective tool allowlist is currently an independent
policy calculation. Runtime enforcement will be added
during workflow integration.

Role instructions are not a security boundary.

Actual execution must continue to use the existing
runtime validation, approval, and sandbox controls.

Phase 6.3 implements immutable workflow task models,
bounded structured plan parsing, agent assignment
validation, dependency graph validation, deterministic
topological sorting, and ready-task calculation.

The offline coding preparation template provides
planning, proposal, review, and test-planning tasks.

Model-generated task plans are treated as untrusted
data and must pass validation before scheduling.

The original workflow goal is supplied by the caller
rather than accepted from the model proposal.

Graph readiness only represents satisfied dependencies.
It does not authorize task execution.

Phase 6.4 implements an independent sequential
workflow engine, immutable task execution states,
validated state transitions, a task executor
protocol, dependency result propagation, and
in-memory execution summaries.

The engine schedules tasks in deterministic
topological order.

Confirmed task failures block dependent tasks.
Independent tasks may continue.

Approval requests and uncertain execution results
suspend the workflow and stop further dispatch.

Execution exceptions are not interpreted as
confirmed external operation failures.

Automatic retries are not supported.

The engine does not provide workflow resume.
Suspension snapshots are not durable checkpoints.

Dependency outputs are untrusted data and do not
grant additional tool permissions.

The initial executor interface is validated
using offline fake executors.

Phase 6.5 implements an independent in-memory
message bus with immutable structured messages,
workflow identifiers, deterministic message
sequences, sender and recipient identities,
task references, timestamps, and bounded payloads.

The initial supported message type is TASK_RESULT.

Messages are generated by the trusted orchestration
layer after a task reports successful completion.

Routing is derived from validated DAG dependencies.
Agents cannot directly choose arbitrary recipients.

The message bus rejects duplicate publications,
unknown tasks, incomplete task results, and
publications with missing dependency results.

Each workflow execution receives an independent
message bus and workflow identifier.

The workflow engine constructs dependency inputs
from structured messages while preserving the
existing dependency output interface.

Message publication failures suspend the workflow
without erasing already completed task states.

Message payloads remain untrusted data.

Message history is in-memory only and does not
provide durable delivery, authenticated provenance,
or distributed communication guarantees.

Phase 6.6 implements workflow-local shared artifact
storage and task-specific context selection.

Each completed task can produce one immutable
artifact reference containing an artifact identifier,
workflow identifier, producer information,
UTF-8 content size, and SHA-256 checksum.

The workflow engine now publishes task results
through artifact references instead of embedding
complete result content in its messages.

Artifact access is restricted to declared direct
task dependencies.

The store rejects duplicate commits, cross-workflow
references, invalid provenance, incomplete tasks,
capacity violations, and integrity mismatches.

Task context selection uses a separate evidence
byte budget and records omitted artifacts.

The legacy dependency output interface remains
available for compatibility. It is not bounded
by the task context evidence budget.

Future model executors must construct prompts
from the selected task context instead of
automatically including all legacy dependencies.

Artifact storage remains in-memory.

The current implementation does not provide
cross-session memory retrieval, authenticated
artifact provenance, encryption, durable storage,
or workflow resume.

Phase 6.7 integrates multi-agent proposal generation
with the existing approval-gated coding RepairLoop.

Each proposal attempt constructs a sequential
planning, coding, and review workflow.

Planning and candidate evidence are transferred
through workflow-local artifacts.

The coder reuses the existing structured source
proposer and deterministic patch generation.

Review acceptance does not constitute human approval.

Workspace modification, test authorization, sandbox
execution, and deterministic repair verification
remain the responsibility of the existing RepairLoop.

A rejected candidate may be regenerated within
the existing bounded repair attempt limit.

Uncertain execution outcomes are not automatically
retried.

The tester role provides advisory analysis of real
test metrics after an eligible repair result.
It cannot change the authoritative verification status.

Role-level model invocation counts and available
provider token usage are recorded independently of
repair proposal attempt counts.

Missing usage remains unknown.

The initial integration uses a maximum planning
output of 2 KiB and candidate patch size of 12 KiB.
Individual role requests are bounded by serialized
byte size.

This phase does not provide general-purpose
tool-using agent execution, enforceable global
monetary budgets, persistent workflow recovery,
or parallel execution.

## Phase 6.8 — Parallel Execution and Global Budget

The orchestration layer supports:

- dependency-aware parallel scheduling
- bounded thread pool execution
- isolated read-only task executors
- shared thread-safe model call budgets
- deterministic coordinator-side result publication
- dependency failure propagation
- bounded evidence exchange
- termination of new scheduling after uncertain outcomes

The existing sequential coding repair workflow remains unchanged
in its approval and workspace mutation behavior.

The global budget limits model call attempts routed through the
budget-aware RoleMeter. Failed provider calls consume their
reserved budget.

Parallel execution remains opt-in and requires trusted isolated
executors. It does not provide process-level security isolation,
automatic cancellation of active external operations, or a hard
monetary spending limit.

## Phase 6.10 — Coding Repair CLI

`devagent repair` dispatches to the existing single-agent repair
loop by default. `--strategy multi` selects the sequential coding
workflow and requires structured source proposals. The CLI passes
the user-supplied model call limit to the workflow's shared budget;
when omitted, the limit is `3 * max_attempts + 1`. A call limit is
not an API token or monetary spending cap.

The multi-agent path reuses the existing approval gate, approved
actions, Docker sandbox, and real test verification. Planner,
coder, reviewer, and tester outputs remain untrusted; reviewer or
tester opinions cannot approve writes or substitute for test
results. User confirmation is required before repair starts and
each sensitive action still requires human approval.

CLI JSON summaries expose bounded proposal metadata and available
per-role usage; they do not include raw role messages, prompts,
source content, or tester notes. Missing usage remains unknown.

The coding workflow is sequential and distinct from the optional
read-only parallel scheduler. Multi-agent workflow recovery is not
persistent; unsuccessful repair does not automatically roll back
approved writes, and external calls cannot be forcibly cancelled.

Across the original and follow-up six-task synthetic evaluation,
both strategies have a verified repair for each task. The original
approval denial is retained rather than replaced by the follow-up.
Multi-agent execution incurred greater overhead and the results do
not demonstrate an accuracy advantage.
