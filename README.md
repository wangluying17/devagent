# DevAgent

An extensible agent runtime for autonomous task execution.

## Overview

DevAgent is an open-source agent runtime designed to enable
large language models to execute complex tasks through
a reusable, extensible, and controlled execution framework.

The project separates agent infrastructure from
domain-specific business logic.

Two planned applications demonstrate the extensibility
of the runtime:

- Coding Agent: software engineering automation
- Career Agent: job matching and application assistance

## Current Features

### Core Agent Runtime

- Provider-independent model interface
- DeepSeek API integration
- Autonomous multi-step agent loop
- Function calling and structured tool feedback
- Unified tool registration and dispatch
- Pydantic-based argument validation
- Maximum execution step limits
- Tool execution history

### Workspace Tools

- Workspace-restricted file listing
- Source code and document reading
- Path traversal prevention
- Symbolic link rejection
- File size and type restrictions

### Command-Line Interface

- Natural language task execution
- Configurable workspace
- Configurable model round budget
- Execution statistics
- Structured error handling

## Architecture

```text
CLI
 |
Agent Runtime
 |
 +-- Model Provider
 |
 +-- Tool Registry
       |
       +-- FileSystemTools
```

The runtime interacts with model providers through
a shared protocol and executes registered tools
through a unified interface.

## Installation

Requirements:

- Python 3.11+
- A DeepSeek API key

```bash
git clone https://github.com/wangluying17/devagent.git
cd devagent

python3 -m venv .venv
source .venv/bin/activate

python -m pip install -e ".[dev]"
```

## Configuration

Create a local environment configuration file:

```bash
cp .env.example .env
```

Set your DeepSeek API key in the `.env` file.

Never commit API keys or private configuration files.

## Quick Start

Inspect the example calculator project:

```bash
devagent "Find arithmetic bugs" --workspace examples/calculator
```

Configure the execution budget:

```bash
devagent "Inspect source code" --workspace examples/calculator --max-steps 5
```

Run the function calling smoke test:

```bash
python scripts/smoke_function_calling.py
```

Run the autonomous agent smoke test:

```bash
python scripts/smoke_agent_loop.py
```

## Testing

```bash
python -m pytest -v
```

Current automated test suite:

| Module | Tests |
| --- | ---: |
| Tool Registry | 10 |
| Agent Runtime | 7 |
| CLI Integration | 7 |
| Total | 24 |

The automated tests use deterministic model responses
and do not require external API calls.

## Development Roadmap

- [x] Phase 0: Project Initialization
- [x] Phase 1: Core Agent Runtime
- [ ] Phase 2: MCP and Skills
- [ ] Phase 3: Context Engineering
- [ ] Phase 4: Memory and Checkpoint Recovery
- [ ] Phase 5: Coding Agent
- [ ] Phase 6: Career Agent and Browser Automation
- [ ] Phase 7: Multi-Agent Orchestration
- [ ] Phase 8: Evaluation and Observability
- [ ] Phase 9: Open-Source Release

## Security and Limitations

The current version provides read-only workspace tools
with application-level path validation.

It does not yet support isolated code execution,
autonomous code modification, browser automation,
persistent memory, or production-grade sandboxing.

Future application workflows will require explicit
human approval for external submissions.

## License

MIT License