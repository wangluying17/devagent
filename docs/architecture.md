# DevAgent Architecture

## Design Objectives

DevAgent aims to provide a reusable agent runtime with:

- extensibility
- provider independence
- reliable task execution
- controlled tool access
- reproducible evaluation

## System Architecture

```mermaid
flowchart TD
    U[User] --> CLI[CLI]
    CLI --> A[Agent Runtime]
    A <--> P[Model Provider]
    P <--> L[DeepSeek API]
    A <--> R[Tool Registry]
    R --> V[Argument Validation]
    V --> F[FileSystemTools]
    F --> W[Workspace]
```

## Core Components

### Model Provider

Abstracts model-specific API requests and response formats.

The runtime depends on a shared ModelProvider protocol
rather than a specific LLM implementation.

### Agent Runtime

Manages the autonomous execution loop, conversation
messages, tool dispatch, execution history,
and termination conditions.

### Tool Registry

Provides tool registration, JSON schema generation,
argument validation, and unified tool execution.

### FileSystemTools

Provides read-only access to supported files
within a configured workspace.

### CLI

Acts as the composition layer responsible for
argument parsing, component initialization,
task execution, and error reporting.

## Agent Execution Flow

1. Receive the user task.
2. Initialize system and user messages.
3. Send messages and tool schemas to the model.
4. Receive the model response.
5. Validate and execute requested tools.
6. Append structured tool results.
7. Repeat until a final answer is generated
   or the execution budget is exhausted.

## Design Decisions

### Custom Agent Loop

Implement the core execution loop directly in Python
to maintain control over message handling,
tool execution, and termination conditions.

### Dependency Injection

Inject model providers and tool registries into
the runtime to reduce coupling and simplify testing.

### Structured Tool Validation

Use Pydantic models to validate model-generated
arguments before executing tools.

### Deterministic Testing

Use fake model providers to verify runtime behavior
without external API dependencies.

## Current Limitations

- No persistent task state
- No independent token budget
- No dynamic MCP tool discovery
- No independent task result verification
- No operating-system-level execution sandbox

## Future Extensions

- MCP client and server
- Dynamic skill discovery
- Context retrieval and compression
- Persistent memory and checkpoints
- Docker-based isolated code execution
- Playwright browser automation
- Multi-agent orchestration
- Evaluation and observability

## Phase 2: MCP and Dynamic Skills

### Agent Harness

The harness acts as the composition and orchestration layer.
It resolves task-specific skills, builds the system prompt,
configures tool execution, and manages task-level resources.

The core agent loop remains independent of concrete model
providers, skill implementations, and MCP servers.

### MCP Client

The reusable MCP client manages stdio subprocesses,
protocol initialization, request timeouts, and connection
lifecycles.

Tool discovery supports pagination and repeated cursor
detection.

### Unified Tool Adapter

The adapter exposes local and MCP tools through the shared
ToolExecutor protocol.

Responsibilities:

- schema transformation
- tool namespacing
- collision detection
- explicit tool authorization
- JSON Schema validation
- result normalization
- synchronous-to-asynchronous execution bridging

### Synchronous and Asynchronous Interoperability

The existing synchronous agent runtime runs inside an
AnyIO worker thread.

MCP sessions remain in the asynchronous event loop.
The adapter uses AnyIO's thread bridge to dispatch MCP
requests without recreating a connection for each call.

```mermaid
sequenceDiagram
    participant H as Harness
    participant A as Agent Worker
    participant T as Tool Adapter
    participant C as MCP Client
    participant S as MCP Server

    H->>C: Initialize connection
    C->>S: Discover tools
    S-->>C: Tool schemas
    H->>A: Run task
    A->>T: Execute tool
    T->>C: Dispatch asynchronous request
    C->>S: Call tool
    S-->>C: Tool result
    C-->>T: MCP result
    T-->>A: Normalized JSON
    A-->>H: Execution result
    H->>C: Close connection
```

### Dynamic Skills Engine

Skill discovery reads metadata from SKILL.md files.
The selector ranks skills using deterministic keyword
matching.

Only the selected skill's complete instructions are loaded
and added to the system prompt.

This implements metadata-level progressive disclosure.

### Trust Boundaries

Workspace documents and tool results are untrusted task data.
Skill instructions must come from trusted, reviewed sources.

Skills cannot grant new tool permissions.

Tool allowlists restrict model-accessible tools but do not
sandbox the MCP server process itself.

### Testing Strategy

The testing strategy combines:

- deterministic unit tests
- fake model providers
- simulated MCP pagination
- real local MCP subprocess integration
- CLI integration tests
- real model smoke tests
- cross-platform continuous integration

### Current Limitations

- stdio transport only
- single filesystem server in the CLI harness
- keyword-based single-skill routing
- no persistent execution state
- no operating-system-level sandbox
- no independent token budget
- no multimodal MCP result processing

### Next Phase

Phase 3 introduces context engineering, including source
code indexing, retrieval, context selection, token budgeting,
and context compression.