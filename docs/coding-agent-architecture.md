# Coding Agent Application Architecture

## Objective

Build a coding application on top of the existing
DevAgent runtime, rather than duplicating the agent loop,
model provider or tool execution infrastructure.

## Application Layers

```mermaid
flowchart TD
    Task[Coding Task] --> App[Coding Application]
    App --> Policy[Capability Policy]
    App --> Harness[Agent Harness]
    Policy --> Registry[Policy Tool Registry]
    Harness --> Runtime[Agent Runtime]
    Runtime --> Registry
    Registry --> Tools[Trusted Tools]
    Runtime --> Provider[Model Provider]
```

## Execution Modes

| Mode | Read | Patch | Test |
|---|---|---|---|
| Analyze | Allow | Deny | Deny |
| Patch | Allow | Approval required | Deny |
| Repair | Allow | Approval required | Approval required |

Phase 5.1 enables only read-only analysis execution.

Patch and repair modes describe future application
capabilities but cannot yet execute them.

## Capability Policy

The application uses explicit tool-name mappings and
deny-by-default capability decisions.

Unknown tool names are rejected.

Tool discovery exposes only immediately permitted tools.

Tool invocation performs an independent policy check
before forwarding requests to the underlying registry.

Approval-required operations remain blocked until a
dedicated approval mechanism is implemented.

## Application Integration

The Coding Agent reuses the existing Agent Harness,
model provider, execution loop and filesystem registry.

The initial application entry point supports local,
nonpersistent read-only analysis.

Context engineering, MCP application integration and
persistent write-capable execution require additional
integration and validation.

## Security Boundaries

Tool names alone do not establish tool safety.

The policy registry assumes that the underlying registry
and its handlers are trusted.

Filesystem path restrictions are enforced by the
underlying filesystem implementation.

The capability policy is not an operating-system sandbox.

Future write and execution capabilities must use
validated patch handling, explicit approval and
isolated execution environments.

## Planned Components

- Phase 5.2: Patch generation and controlled application
- Phase 5.3: Docker sandbox
- Phase 5.4: Test execution and structured results
- Phase 5.5: Human-in-the-loop approval
- Phase 5.6: Autonomous repair loop
- Phase 5.7: Coding agent evaluation
- Phase 5.8: Application CLI and release