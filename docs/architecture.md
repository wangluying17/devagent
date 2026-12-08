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