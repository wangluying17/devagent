# Changelog

All notable changes to DevAgent are documented here.

## [0.7.0]

### Added

- FastAPI application factories with disabled, simulated and explicitly
  enabled coding runtime modes.
- Bounded background task queue, cooperative cancellation and in-memory
  task lifecycle tracking.
- Server-sent task and approval events with replay, bounded history,
  heartbeats and reconnect support.
- Human approval API for patch and test operations, including bounded
  previews, expiration and single-use decisions.
- Opt-in coding runtime integration with workspace validation, model-data
  consent and the existing approval-gated repair and Docker test workflow.
- React dashboard for task status, approval decisions and live events.
- Single-origin local dashboard deployment and a simulated Docker Compose
  demo with a non-root user and read-only root filesystem.
- Offline ASGI workflow evaluation for simulated approval, denial and
  cancellation, including source-integrity and event-replay checks.

### Security

- Runtime `/api/v1` requests require a configured Bearer Token. Local host
  and origin checks, workspace restrictions and bounded request bodies
  provide additional application-level safeguards.
- The simulated demo does not invoke a model, apply patches or run tests.

### Limitations

- The service is intended for trusted local, single-user use; it does not
  provide production multi-tenant security or operating-system isolation.
- Service tasks, approvals and events are held in memory and lost on
  restart. Already-started external operations cannot be forcibly stopped
  or automatically rolled back.
- Simulated ASGI evaluation does not measure real model repair, browser or
  network performance and does not establish verified code repair.

## [0.6.0]

### Added

- Multi-agent role models, registry, task planning, dependency
  graphs, sequential workflows, bounded messages and artifacts.
- Sequential planner, coder, reviewer and tester collaboration
  integrated with the approval-gated coding repair workflow.
- Optional bounded parallel scheduling for isolated read-only
  tasks and a shared model call budget.
- `devagent repair --strategy multi` with bounded model calls,
  human approval and structured execution summaries.
- Six-task synthetic comparison of single-agent and multi-agent
  repair, including a separately recorded follow-up experiment.

### Limitations

- Multi-agent coding repair remains sequential; the parallel
  scheduler is a separate read-only capability.
- Model call budgets do not guarantee token or monetary limits.
- Multi-agent workflow recovery is not persistent; automatic
  rollback and forced cancellation of external calls are absent.
- The synthetic results do not establish a multi-agent accuracy
  advantage, and coordination has greater overhead.

## [0.5.0]

### Added

- Coding Agent execution policies for analyze, patch
  and repair modes.
- Strict unified diff preview and approved patch
  application.
- Docker-isolated Python and pytest execution.
- Structured test reports and regression comparison.
- Explicit human approval with operation digests,
  expiration and single-use authorization.
- Bounded autonomous repair with model failure feedback.
- Invalid hunk feedback and limited proposal retries.
- Structured source proposals with deterministic
  unified diff generation.
- Independent holdout verification and coding
  benchmark evaluation.
- Interactive `devagent repair` CLI with provider
  usage accounting and JSON execution summaries.

### Security

- Existing workspace files are modified only after
  explicit approval.
- Model-generated patches are restricted to authorized
  Python source files.
- Sandbox execution uses a restricted local container.
- Missing usage and unverified repairs remain explicit.

### Limitations

- Single-file Python patches per repair attempt.
- No automatic rollback for unsuccessful repair tasks.
- No durable recovery of coding repair executions.
- Limited synthetic benchmark coverage.

## [0.4.0]

### Added

- Persistent execution domain models and state machine.
- SQLite execution store with transactional persistence.
- Structured execution event logging.
- Integrity-checked, versioned execution checkpoints.
- Model response and tool result recovery.
- Persistent model-round budget and token usage tracking.
- Configuration and workspace fingerprint validation.
- Lease renewal and database-level fencing.
- Approval-bound ownership takeover.
- Unified recovery planning and blocker detection.
- Persistent Agent Loop and Harness integration.
- Checkpoint-based runtime resumption.
- Stateful CLI with session and run management.
- Committed final answer retrieval.
- Recovery evaluation and persistence documentation.

### Changed

- Agent execution supports optional persistence while
  retaining the original nonpersistent mode.
- Execution results expose session and run identifiers.
- DeepSeek SDK automatic retries can be explicitly disabled.
- Persistent CLI model requests disable automatic retries.

### Safety

- Unknown external operation outcomes are not
  automatically replayed.
- Recovery preserves the original execution budget.
- Terminal runs cannot be taken over.
- Stale ownership and approval references are rejected.
- Sensitive execution persistence requires explicit consent.

### Testing

- SQLite transaction rollback and concurrency tests.
- Checkpoint integrity and lifecycle validation.
- Abrupt subprocess termination tests.
- Concurrent takeover and stale fencing tests.
- Local and MCP runtime integration tests.
- Persistent CLI and approved recovery tests.

### Limitations

- Persistent execution is limited to supported read-only tools.
- Recovery approvals depend on trusted operator attestations.
- Execution databases are not encrypted.
- Exactly-once external execution is not guaranteed.
- Cross-task semantic memory is not automatically injected.
## [0.3.0] - Phase 3 (Unreleased)

### Added

- AST-aware repository indexing and BM25, embedding, and hybrid retrieval.
- Context budgeting, history compression, evidence eviction, and independent finalization context.
- Range-aware evidence deduplication, coverage-aware selection, and evidence diagnostics.
- Bounded range reads, per-round token usage, and partial failure metrics.
- Offline end-to-end evaluation summarization and usage recovery tools.

### Changed

- Track raw execution history separately from the budgeted model request.
- Assemble the last model request from selected, explicitly untrusted evidence without tool schemas.

### Fixed

- Report actual API usage in historical evaluation summaries.
- Handle oversized context and file ranges while retaining failure diagnostics.
- Reject DSML tool-protocol text as a final answer and guard model-round exhaustion.

### Evaluation

- Document frozen-corpus retrieval measurements, offline replay, and separately reported real API runs.
- Preserve unknown task-quality labels and incomplete usage for failed historical runs.

### Known Limitations

- Small evaluation samples do not establish general accuracy or API cost improvement.
- Final evidence and model answers may omit or misinterpret material; review remains necessary.
- Workspace path checks are application-level controls, not an operating-system sandbox.

## [0.2.0] - MCP and Skills

### Added

- Custom filesystem MCP server.
- Reusable MCP client with stdio transport.
- Dynamic tool discovery and pagination.
- Unified local and MCP tool adapter.
- Namespaced tool registration.
- Explicit MCP tool allowlists.
- Dynamic JSON Schema validation.
- AnyIO-based synchronous and asynchronous bridging.
- SKILL.md-based skills engine.
- Lazy skill instruction loading.
- Multilingual keyword-based skill routing.
- Agent harness orchestration layer.
- Explicit and automatic skill activation.
- Coding and career analysis examples.
- GitHub Actions continuous integration.

### Changed

- Abstracted tool execution through a shared protocol.
- Extended the CLI with MCP and skill configuration.
- Updated architecture and project documentation.
- Expanded the automated test suite from 24 to 64 tests.

## [0.1.0] - Core Agent Runtime

### Added

- Project structure and development configuration.
- DeepSeek model provider.
- Provider-independent agent interface.
- Workspace-restricted filesystem tools.
- Pydantic-based tool registry.
- Function calling support.
- Autonomous multi-step agent loop.
- Execution step limits.
- Command-line interface.
- Initial suite of 24 automated tests.
