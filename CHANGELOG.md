# Changelog

All notable changes to DevAgent are documented here.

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
