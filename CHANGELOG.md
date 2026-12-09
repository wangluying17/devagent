# Changelog

All notable changes to DevAgent are documented here.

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