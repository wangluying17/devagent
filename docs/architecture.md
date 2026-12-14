# DevAgent Architecture

DevAgent separates model inference, agent execution, tools, context management,
and task-specific skills. Its present applications are read-only coding review
and career matching examples, not full autonomous coding or application systems.

## Execution architecture

```mermaid
flowchart LR
    U[User task] --> H[CLI and harness]
    H --> S[Optional skill selection]
    S --> C[Context engine]
    C --> A[Agent loop]
    A --> P[Model provider]
    P --> A
    A --> R[Tool registry / adapter]
    R --> L[Local tools]
    R --> M[MCP client and server]
    L --> W[Workspace]
    M --> W
    R --> A
```

The harness validates the workspace, resolves an optional trusted skill,
composes the system prompt and selects local or MCP tool execution. The agent
depends on provider and tool-executor protocols; DeepSeek is the current
concrete provider. MCP mode keeps its stdio session open while the synchronous
agent runs in an AnyIO worker, bridging validated tool calls to the event loop.
The CLI exposes only the explicitly allowed filesystem MCP tools.

## Context and execution flow

1. Initialize the original system/user messages and tool schemas. When
   retrieval is enabled, the context engine indexes the workspace and retrieves
   evidence with BM25, embedding, or hybrid RRF. Budget-only mode skips
   indexing. The budget manager selects chunks within an estimated input budget.
2. Keep a complete raw execution history in memory. For each ordinary model
   round, create a separate request with current step guidance, selected
   initial evidence and the execution history. Tool outputs are untrusted data.
3. Check estimated input against the total budget less output reservation.
   Compression replaces eligible older tool results with marked metadata and
   previews without changing the raw history or tool-call identifiers. If
   needed, initial evidence is evicted; recent results can be compacted as a
   last resort. Uncompressible mandatory input raises a budget exception.
4. A valid answer may end the task early. The last allowed round instead builds
   an independent finalization context from successful raw tool results and
   selected initial evidence. It sends only system/user messages, without
   tool schemas or tool-call history. Source lines are deduplicated by path,
   line and content; conflicts are marked. Compact contiguous ranges are
   prioritized by query terms, structure, coverage, source, recency and cost.
   The request reports omitted evidence and treats all evidence as untrusted.
5. The loop rejects empty answers, DSML tool-protocol markup in final text,
   and a structured tool request on the last permitted round. The bounded
   `max_steps` loop and explicit exhaustion exception prevent extra rounds.
   A normal return indicates execution completion, not verified task quality.

The default configured total is 12,000 estimated tokens with 2,048 reserved
for output when a context engine is enabled, yielding a 9,952 estimated input
limit. The estimator is not a tokenizer or billing measurement. Baseline mode
does not apply this limit to ordinary rounds; its independent finalization
request is budgeted. Embedding and hybrid require optional dependencies and a
cached model for offline use.

## Tools and trust boundaries

The filesystem tools expose supported files inside the workspace, reject
absolute and parent paths, hidden paths and symlinks, and cap full-file size.
Range reads preserve line numbers, cap returned lines and bytes, and indicate
truncation and continuation. Local calls use Pydantic validation; the MCP
adapter validates discovered JSON schemas, namespaces tools and normalizes
results. Only reviewed skills and trusted MCP servers should be loaded.

These are application-level controls, **not an operating-system sandbox**.
An MCP server is a separate process and its access is not constrained by the
client's workspace checks. Skills cannot authorize new tool permissions. No
external submission mechanism is provided by the current examples.

## Observability and failure handling

The provider records API usage separately from assistant messages when a
complete response supplies it. Per-round metrics distinguish estimated history
compression, evidence eviction and net finalization savings. These estimates
are not actual API costs. Tool diagnostics report filtered metadata, not source
contents or raw arguments; finalization diagnostics report selected and
omitted ranges and estimated costs.

The harness snapshots partial execution on failure, retaining attempted and
completed rounds, completed tool calls and available usage. The CLI unwraps
nested exception groups and reports safe error types; missing usage is not
invented. Response and evidence quality still need independent review.

## Current limitations and future work

- The CLI currently uses a single filesystem MCP server over stdio and
  deterministic single-skill keyword routing.
- Retrieval and finalization ranking are heuristics; selected evidence can be
  incomplete and the model can still produce incorrect claims or citations.
- There is no persistent task state, checkpoint recovery, independent answer
  verification, multimodal MCP result handling or OS-level execution sandbox.
- Memory, fuller coding/career workflows, broader orchestration and evaluation
  infrastructure remain future work.

Offline tests use fake model providers and embeddings and include real local
MCP subprocess integration. Real API experiments are separately reported in
the evaluation documents and are not run by the offline test suite.

## Persistent Runtime Architecture (v0.4.0)

### Component overview

```mermaid
flowchart TD
    CLI[State CLI] --> Harness[Agent Harness]
    Harness --> Agent[Agent Loop]
    Agent --> Context[Context Engine]
    Agent --> Provider[Model Provider]
    Agent --> Tools[Local or MCP Tools]
    Agent --> Persistence[Persistence Controller]

    Persistence --> Store[Execution Store]
    Store --> SQLite[(SQLite)]

    SQLite --> Session[Session]
    SQLite --> Run[Run]
    SQLite --> Event[Execution Event]
    SQLite --> Checkpoint[Checkpoint]

    Recovery[Recovery Engine] --> Store
    Recovery --> Validation[Recovery Validation]
    Recovery --> Takeover[Approved Ownership Takeover]
    Takeover --> Persistence
```

### Data model

| Entity | Responsibility |
|---|---|
| Session | Groups related execution runs |
| Run | Stores execution status, budget and ownership |
| ExecutionEvent | Records lifecycle transitions and operation metadata |
| Checkpoint | Stores validated recoverable execution snapshots |

Session reuse groups tasks without automatically
injecting historical conversations into model requests.

### Execution state machine

```mermaid
stateDiagram-v2
    [*] --> PENDING
    PENDING --> RUNNING
    PENDING --> INTERRUPTED
    PENDING --> FAILED
    RUNNING --> WAITING_TOOL
    WAITING_TOOL --> RUNNING
    RUNNING --> COMPLETED
    RUNNING --> FAILED
    WAITING_TOOL --> FAILED
    RUNNING --> INTERRUPTED
    WAITING_TOOL --> INTERRUPTED
    INTERRUPTED --> RUNNING: Validated recovery
    INTERRUPTED --> FAILED
    COMPLETED --> [*]
    FAILED --> [*]
```

### Durable operation boundaries

Model and tool operations follow an intent-and-result
persistence protocol.

```mermaid
sequenceDiagram
    participant Agent
    participant Store
    participant External as Model or Tool

    Agent->>Store: Persist operation intent and checkpoint
    Store-->>Agent: Commit successful
    Agent->>External: Invoke operation
    External-->>Agent: Return response
    Agent->>Store: Persist result and updated checkpoint
    Store-->>Agent: Commit successful
```

If execution stops between intent persistence and result
persistence, the operation outcome is treated as unknown.

Unknown outcomes are not interpreted as successful or
automatically replayable.

### Recovery pipeline

```mermaid
flowchart TD
    A[Load persisted run] --> B[Validate checkpoint]
    B --> C[Validate event history]
    C --> D[Recover model round budget]
    D --> E[Recover committed and pending tools]
    E --> F[Verify execution configuration]
    F --> G[Verify workspace fingerprint]
    G --> H[Assess ownership and lease]
    H --> I{Recovery blockers}
    I -->|Present| J[Reject or require reconciliation]
    I -->|Absent| K[External approval]
    K --> L[Transactional ownership takeover]
    L --> M[Restore execution history]
    M --> N[Continue Agent Loop]
```

### Concurrency control

The SQLite execution store uses:

- BEGIN IMMEDIATE transactions
- Optimistic version checks
- Ownership identifiers
- Monotonically increasing fencing epochs
- Expiring execution leases
- Atomic checkpoint and lifecycle event persistence

Ownership takeover preserves committed execution
progress and increments the fencing epoch.

Lease expiration alone does not prove executor
quiescence or external operation termination.

### Context preservation

Persistent checkpoints retain original conversation
history, selected initial retrieval evidence, committed
model responses, tool results and round metrics.

Transient context compression remains separate from
the original durable execution history.

Recovery preserves the original model-round budget.

### Architectural limitations

- No independently authenticated takeover approvals
- No exactly-once external execution guarantee
- No distributed process termination mechanism
- No encrypted execution database
- No atomic filesystem snapshot
- No automatic cross-task semantic memory
- No automatic replay of unknown external operations

Write-capable coding tools and sandboxed execution
are handled in subsequent application development.