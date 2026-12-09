# DevAgent

An extensible agent runtime for autonomous task execution,
powered by MCP, dynamic skills, and a custom agent harness.

[![CI](https://github.com/wangluying17/devagent/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/wangluying17/devagent/actions/workflows/ci.yml)

## Overview

DevAgent is an open-source agent execution framework that
separates model inference, task orchestration, tool execution,
context management, and domain-specific skills.

The project aims to provide reusable infrastructure for
multiple agent applications, including:

- Coding Agent: software engineering automation
- Career Agent: job matching and application assistance

Both applications currently support read-only analysis
through a shared agent runtime.

## Features

### Core Agent Runtime

- Provider-independent model interface
- DeepSeek API integration
- Custom autonomous multi-step execution loop
- Function calling and structured tool feedback
- Configurable execution budgets
- Tool execution history
- Dependency injection and protocol-based abstraction

### MCP Integration

- Custom filesystem MCP server
- Reusable configuration-driven MCP client
- Standard stdio communication
- Dynamic tool discovery and pagination
- Connection lifecycle management
- Request timeout configuration

### Unified Tool Execution

- Local and MCP tool adapters
- MCP-to-function-calling schema transformation
- Namespaced tool registration
- Tool collision detection
- Explicit tool allowlists
- Pydantic and JSON Schema validation
- Synchronous-to-asynchronous thread bridging
- Structured tool result normalization

### Dynamic Skills Engine

- SKILL.md-based skill definitions
- YAML metadata validation
- Dynamic skill discovery
- Progressive disclosure of skill instructions
- Multilingual keyword-based routing
- Explicit and automatic skill activation
- Ambiguous routing fallback

### Agent Harness

- Unified task orchestration
- System prompt composition
- Local and MCP execution modes
- Shared coding and career analysis workflows
- Task-level resource lifecycle management

## Architecture

```mermaid
flowchart TD
    U[User Task] --> CLI[CLI]
    CLI --> H[Agent Harness]
    H --> S[Skills Engine]
    S --> D[Skill Discovery]
    D --> R[Skill Routing]
    R --> ACT[Skill Activation]
    ACT --> P[Prompt Composition]
    P --> A[Agent Runtime]
    H --> A
    A <--> L[Model Provider]
    A <--> T[Unified Tool Adapter]
    T --> LT[Local Tools]
    T --> MC[MCP Client]
    MC <--> MS[MCP Server]
    LT --> W[Workspace]
    MS --> W
```

## Installation

Requirements:

- Python 3.11 or later
- A DeepSeek API key for real model execution

```bash
git clone https://github.com/wangluying17/devagent.git
cd devagent

python3 -m venv .venv
source .venv/bin/activate

python -m pip install -e ".[dev]"
```

## Configuration

```bash
cp .env.example .env
```

Configure your DeepSeek API key in `.env`.

Never commit API keys, private credentials, or personal data.

## Quick Start

Run the following commands from the DevAgent repository root.

### List Available Skills

```bash
devagent --list-skills
```

### Local Tool Execution

```bash
devagent "Find arithmetic bugs" --workspace examples/calculator
```

### MCP Tool Execution

```bash
devagent "Inspect source code" --workspace examples/calculator --mcp
```

### Explicit Skill Activation

```bash
devagent "Find arithmetic bugs" \
  --workspace examples/calculator \
  --skill code-reviewer
```

### Automatic Skill Selection

```bash
devagent "Review code and find bugs" \
  --workspace examples/calculator \
  --mcp \
  --auto-skill
```

### Career Analysis

```bash
devagent "Analyze resume and job description matching" \
  --workspace examples/career \
  --mcp \
  --auto-skill
```

The career example uses fictional candidate profiles and
job descriptions.

## Built-in Skills

| Skill | Purpose |
| --- | --- |
| code-reviewer | Evidence-based source code review |
| bug-fixer | Defect diagnosis and repair recommendations |
| job-matcher | Candidate-to-job matching analysis |

New skills can be added by creating a skill directory
containing a valid SKILL.md file.

## Project Structure

```text
devagent/
├── .github/workflows/
├── docs/
├── examples/
│   ├── calculator/
│   └── career/
├── scripts/
├── skills/
├── src/devagent/
│   ├── mcp/
│   │   ├── servers/
│   │   ├── adapter.py
│   │   └── client.py
│   ├── providers/
│   ├── runtime/
│   │   ├── harness.py
│   │   └── loop.py
│   ├── skills/
│   ├── tools/
│   ├── cli.py
│   └── config.py
├── tests/
└── pyproject.toml
```

## Testing

```bash
python -m pytest -v
python -m pip check
```

Current automated test suite:

| Module | Tests |
| --- | ---: |
| Tool Registry | 10 |
| Agent Runtime | 7 |
| CLI Integration | 7 |
| MCP Client | 6 |
| MCP Adapter | 10 |
| Skills Engine | 13 |
| Harness Integration | 11 |
| Total | 64 |

Automated tests use deterministic model responses and
real local MCP communication without requiring LLM API keys.

## Continuous Integration

GitHub Actions runs dependency checks, syntax checks,
automated tests, and local smoke tests on macOS and Ubuntu
with Python 3.11.

## Security and Limitations

- Workspace-restricted read-only filesystem tools.
- Explicit MCP tool allowlists.
- Structured tool argument validation.
- Trusted local skill directories.
- No automatic external submissions.
- No autonomous code modification or execution sandbox.
- No persistent memory or checkpoint recovery.

Current filesystem restrictions are application-level
controls rather than operating-system-level isolation.

Only launch trusted MCP servers and load reviewed skills.
Do not use an untrusted repository as a skill directory.

The current skill selector uses deterministic keyword
matching rather than semantic retrieval.

## Roadmap

- [x] Phase 0: Project Initialization
- [x] Phase 1: Core Agent Runtime
- [x] Phase 2: MCP and Dynamic Skills
- [ ] Phase 3: Context Engineering
- [ ] Phase 4: Memory and Checkpoint Recovery
- [ ] Phase 5: Coding Agent
- [ ] Phase 6: Career Agent
- [ ] Phase 7: Multi-Agent Orchestration
- [ ] Phase 8: Evaluation and Observability
- [ ] Phase 9: Open-Source Release

## License

MIT License