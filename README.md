# devagent
An extensible agent runtime for autonomous software engineering, powered by LLMs, MCP, skills, and sandboxed execution.
# DevAgent

An extensible agent runtime for autonomous
software engineering.

## Overview

DevAgent aims to enable large language models to
understand code repositories, plan development tasks,
execute tools, modify code, and verify results
within a controlled execution environment.

The project focuses on agent infrastructure rather
than complex user interfaces.

## Development Status

The project is currently under active development.

## Roadmap

- [x] project initialization
- [x] command-line interface
- [x] basic automated testing
- [ ] LLM provider integration
- [ ] function calling
- [ ] autonomous agent loop
- [ ] tool registry
- [ ] MCP client and server
- [ ] dynamic skill loading
- [ ] context engineering
- [ ] memory and checkpointing
- [ ] sandboxed execution
- [ ] multi-agent orchestration
- [ ] evaluation and observability

## Technology Stack

Current:

- Python
- Pytest
- Git

Planned:

- DeepSeek API
- MCP
- LangGraph
- SQLite
- FAISS
- Docker
- Langfuse

## Quick Start

Requires Python 3.11 or above.

    git clone https://github.com/wangluying17/devagent.git
    cd devagent

    python3.11 -m venv .venv
    source .venv/bin/activate

    python -m pip install -e ".[dev]"

    devagent "Inspect the main.py file"

## Testing

    python -m pytest -v

## License

MIT License.