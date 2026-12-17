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

## Docker Sandbox

Phase 5.3 introduces disposable Docker-based execution
environments for Python coding tasks.

The sandbox is separate from the agent loop and the
patch engine.

### Execution Lifecycle

```mermaid
flowchart TD
    A[Source Workspace] --> B[Bounded Python Snapshot]
    B --> C[Resolve Local Docker Endpoint]
    C --> D[Validate Local Image]
    D --> E[Create Restricted Container]
    E --> F[Execute Predefined Python Command]
    F --> G[Bounded Output Capture]
    G --> H[Inspect Container Exit State]
    H --> I[Force Container Cleanup]
    I --> J[Return Structured Result]
```

### Supported Commands

- Python version inspection
- Execution of a validated Python source file
- Standard library unittest discovery

Arbitrary shell commands are not exposed.

### Default Resource Limits

| Resource | Limit |
|---|---|
| Image | python:3.11-slim |
| CPU | 1 core |
| Memory | 256 MiB |
| Process count | 64 |
| Execution timeout | 30 seconds |
| Captured output | 64 KiB |
| Temporary filesystem | 64 MiB |
| Workspace snapshot | 4 MiB |
| Source files | 200 |
| Individual source file | 128 KiB |

### Isolation Controls

- Local Unix Docker endpoints only
- Immutable local image ID selection
- No automatic image pulling
- No external container networking
- Non-root container execution
- All Linux capabilities dropped
- No new privileges
- Read-only container root filesystem
- Read-only workspace snapshot
- Bounded temporary filesystem
- Disabled persistent container logging
- Isolated Docker CLI configuration

Hidden paths, unsupported file types and symbolic links
are excluded or rejected during snapshot construction.

Host application credentials are not intentionally
passed to the container environment.

### Result Semantics

| Status | Meaning |
|---|---|
| completed | Container execution ended |
| timeout | Execution exceeded its time limit |
| output_limit | Captured output exceeded its limit |

A completed execution may have a nonzero exit code.

Infrastructure failures and unconfirmed container
cleanup are reported as exceptions.

An interrupted execution does not have an invented
exit code.

### Reliability and Security Limitations

Docker isolation does not provide a complete security
boundary against all malicious code or container escapes.

The Docker daemon, local image and application caller
must be trusted.

Workspace snapshot creation assumes the source directory
is not subject to hostile concurrent manipulation.

Python source files may themselves contain sensitive
information. Snapshot filtering is not a secret scanner.

Forced cleanup is attempted in all normal failure paths.
Abrupt host process termination or daemon failures may
leave residual containers.

The execution timeout applies to the attached container
execution command. Environment checks, image inspection,
container creation and cleanup have separate limits.

The current sandbox does not install dependencies
automatically or copy arbitrary project configuration.

A zero exit code from unittest discovery does not prove
that any tests were discovered.

The sandbox is not exposed as an executable model tool
until the human approval mechanism is implemented.

### Validation

The sandbox is evaluated through mocked Docker control
tests, real subprocess resource-limit tests, opt-in
Docker integration tests and a calculator repair smoke
test.

The calculator smoke test compares failing baseline
tests with passing tests after a controlled patch.

## Structured Test Execution

Phase 5.4 extends the Docker sandbox with a dedicated
pytest execution environment and structured test feedback.

### Test Image

The devagent-pytest:0.1.0 image is built from the existing
Python sandbox image with pinned pytest dependencies.

Dependencies are installed during an explicit image
build rather than during agent-controlled execution.

The sandbox continues to enforce its existing network,
filesystem, privilege and resource restrictions.

### Structured Reporting

A dedicated pytest runner uses collection and runtest
hooks to capture test outcomes.

Each collected case includes:

- Test node ID
- Outcome
- Execution phase
- Exception type
- Bounded diagnostic detail

Collection errors and skipped collection events are
reported separately from individual test cases.

Reports are serialized as versioned JSON and transported
through bounded container output.

The runner supports a maximum of 200 collected cases
and a maximum serialized report size of 96 KiB.

The host validates report structure, unique test node IDs,
exit code consistency and allowed outcome transitions.

### Result Classification

A successful process exit alone does not establish
successful test execution.

Missing reports, malformed reports, duplicate reports,
inconsistent exit codes and incomplete execution cannot
produce a successful suite result.

Skipped tests and unexpected passes are distinguished
from fully passing tests.

Pass rate uses all collected test cases as its denominator.
When no reliable case results exist, pass rate is unavailable.

### Regression Analysis

Baseline and candidate results are compared by test node ID.

The comparison identifies:

- Fixed tests
- Newly regressed tests
- Removed tests
- Added tests
- Image identity changes
- Pass rate changes

A verified repair requires an initially failing baseline,
a fully passing candidate, at least one fixed case,
the same test set and the same execution image.

### Agent Feedback

The feedback builder produces bounded JSON containing
test statistics and selected failure evidence.

A maximum of ten issue records are included, with an
explicit count of omitted records.

Raw terminal output is not included in model feedback.

### Security and Reliability Limitations

Structured reports are generated inside the container
and must be treated as untrusted execution evidence.

Arbitrary Python code may manipulate pytest or attempt
to forge test results.

Structural validation detects malformed or inconsistent
reports but does not authenticate execution evidence.

Stable test node IDs do not prove unchanged test content.
The calculator smoke test checks the test file digest
independently before accepting its repair.

The current implementation supports Python source
snapshots and preinstalled test dependencies only.

Image dependencies are version-pinned but are not yet
fully hash-locked.

Human approval, trusted test protection and autonomous
repair orchestration are implemented in subsequent phases.

## Human-in-the-loop approval

DevAgent separates coding permission from operation
authorization.

CodingPolicy determines whether an operation is permitted
in a coding mode. ApprovalGate manages explicit human
authorization for permitted operations.

### Approval lifecycle

An approval begins in the pending state and can be
approved, denied, or expired.

An approved request can be consumed only once. Authorization
is consumed before the external operation begins, including
operations that subsequently fail.

Each approval is bound to:

- Run identity
- Workspace identity
- Operation type
- Operation digest
- Expiration deadline

Patch authorization includes the exact unified diff and
Patch Engine preview digest.

Test authorization includes the test command, sandbox
limits, and a bounded fingerprint of visible Python sources.

### Execution workflow

ApprovedCodingActions connects approval requests to the
Patch Engine and structured pytest execution.

The model must not have access to the approval issuance
interface. Approval decisions belong to the trusted human
interaction layer.

### Auditability

Approval state transitions produce structured audit events
without storing patch contents or test output.

### Limitations

Approvals are process-local and are not restored after
process termination.

The monotonic expiration clock is not a portable timestamp.

Approval consumption does not prove that an external
operation completed successfully.

Source fingerprinting does not provide a filesystem lock.
A quiescent workspace is required, and concurrent changes
between fingerprinting and execution remain a limitation.

Test approval does not authenticate test reports or establish
that the tests are sufficient to prove correctness.

Persistent approval records and recovery integration are
outside the scope of this phase.

## Autonomous repair loop

DevAgent implements a bounded repair workflow that separates
model reasoning from authorized code execution.

The workflow consists of:

1. Establish a baseline test result.
2. Request a patch proposal from the model.
3. Validate the proposed source file and diff.
4. Request human approval for the patch.
5. Apply the authorized patch.
6. Request human approval for regression testing.
7. Compare the candidate result with the original baseline.
8. Repeat with updated failure feedback when necessary.

### Model proposal

ModelPatchProposer uses the existing provider interface.

The model receives the task, explicit editable source files,
attempt limits, and bounded structured test feedback.

No tool schemas are exposed to the proposal model.

Each proposal may modify only one explicitly authorized
existing Python source file.

### Verification

Repair verification requires:

- A complete failing baseline.
- A complete passing candidate.
- An unchanged test case set.
- The same sandbox image.
- At least one fixed test.
- No previously passing tests regressing.

The repair loop checks visible Python source snapshots
before and after operations. Unexpected source changes
cause the execution to stop.

### Termination

The repair loop stops when:

- Repair verification succeeds.
- The baseline already passes.
- Human approval is denied.
- No valid patch is proposed.
- The test set or sandbox image changes.
- A previously passing test regresses.
- The repair attempt limit is reached.
- Execution or authorization fails.

### Limitations

The current implementation is restricted to existing
Python source files and single-file patches per attempt.

The workspace must remain quiescent during execution.
Source snapshots are not filesystem locks.

Failed repair attempts can leave authorized modifications
in the workspace. Automatic rollback is not provided.

Passing tests do not prove general program correctness.
Test reports may be influenced by repository code.

Repair orchestration is process-local. Persistent recovery,
approval replay, and CLI integration are separate concerns.

## Coding repair CLI

The `devagent repair` subcommand provides an interactive
entry point for the bounded autonomous repair workflow.

Unlike the benchmark subprocess adapter, the CLI uses
the existing provider directly through dependency
injection.

The model provider is initialized lazily. A denied
baseline execution or an already passing baseline
does not require a model proposal.

Structured source proposals are the default.
Unified diff proposals remain available for comparison.

The CLI separates human-readable approval prompts
from optional JSON execution summaries.

Usage metrics are collected from observed provider
responses. Missing or stale usage is not counted
as complete consumption.

The existing task execution and persistent state
commands remain separate from the coding repair CLI.

Repair approvals are process-local. Interrupted repair
execution does not provide automatic rollback or
persistent continuation.

The repair CLI requires an interactive terminal and
does not provide automatic approval for live patches.