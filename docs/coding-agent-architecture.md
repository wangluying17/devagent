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

## Patch Generation and Controlled Application

Phase 5.2 introduces a controlled patch engine for
modifying existing Python source files.

### Components

- Unified diff generation
- Strict diff parsing
- Exact hunk matching
- File snapshot collection
- SHA-256 content fingerprints
- Immutable patch previews
- Explicit preview confirmation
- Atomic per-file replacement
- Best-effort multi-file rollback

### Patch Lifecycle

```mermaid
flowchart TD
    A[Proposed Unified Diff] --> B[Parse and Validate]
    B --> C[Read Original Files]
    C --> D[Apply Hunks in Memory]
    D --> E[Generate Patch Preview]
    E --> F[Operator Confirmation]
    F --> G[Revalidate All Targets]
    G --> H{Validation Successful}
    H -->|No| I[Reject Patch]
    H -->|Yes| J[Atomic File Replacement]
    J --> K{All Changes Successful}
    K -->|Yes| L[Return Modified Paths]
    K -->|No| M[Attempt Reverse Rollback]
    M --> N[Report Failure and Unrestored Paths]
```

### Supported Patch Format

The patch engine supports a restricted unified diff format
with paired a/path and b/path headers and exact hunk
coordinates.

The engine does not perform fuzzy patch matching.

Only existing UTF-8 Python files using LF line endings
are supported.

### Resource Limits

| Resource | Limit |
|---|---:|
| Patch size | 128 KiB |
| Individual source file size | 128 KiB |
| Modified files per patch | 8 |
| Hunks per patch | 64 |
| Relative path length | 512 characters |

### Filesystem Safety

The engine rejects:

- Absolute paths and path traversal
- Hidden path components
- Unsupported file extensions
- Symbolic links and hard links
- Nonregular files
- Missing target files
- Invalid or oversized source content
- Duplicate file targets
- Unsupported file creation, deletion and renaming
- Stale patch previews

Directory traversal uses descriptor-relative filesystem
operations with O_NOFOLLOW.

Target files are checked before reading, before replacement
and after the complete patch has been applied.

### Preview Confirmation

The preview digest binds the proposed patch, workspace
identity, original file snapshots and replacement content.

The caller must explicitly provide the matching digest.

This digest is a confirmation mechanism, not a signed
authorization credential or independently verified
human approval.

### Failure Handling

Each individual file is replaced through a temporary
file in its target directory.

If a later operation fails, previous replacements are
rolled back in reverse order when possible.

Unexpected external modifications are not overwritten
during rollback.

Incomplete rollback is reported explicitly.

### Security and Reliability Limitations

The patch engine assumes an exclusively controlled
workspace and a trusted application caller.

Filesystem metadata checks reduce race conditions but
do not establish complete protection against hostile
concurrent filesystem manipulation.

Per-file replacement is atomic, but multi-file patch
application is not an atomic filesystem transaction.

The rollback journal is held in memory and cannot
guarantee recovery after process termination.

Ordinary permission bits are preserved, but file inode
identity, timestamps, ownership group, ACLs and extended
attributes are not guaranteed to be preserved.

Patch validation does not establish Python syntax
correctness or behavioral correctness.

The patch engine is not exposed as an executable model
tool until the human approval mechanism is implemented.

### Evaluation

The phase includes tests for diff generation, hunk
application, path restrictions, stale previews,
confirmation requirements, multi-file modification,
atomic replacement and rollback failure reporting.