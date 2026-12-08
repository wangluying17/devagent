# DevAgent

An extensible agent runtime for autonomous task execution.

## Overview

DevAgent is an open-source project designed to enable
large language models to execute complex tasks through
a reusable and controlled agent runtime.

The project focuses on:

- autonomous agent execution
- function calling and MCP integration
- dynamic skill discovery
- context engineering and memory
- task persistence and recovery
- secure execution and human approval
- evaluation and observability

## Planned Applications

### Coding Agent

- repository analysis
- automated bug fixing
- test execution
- feedback-driven self-correction

### Career Agent

- job description analysis
- candidate-job matching
- grounded application content generation
- browser-based form filling
- human approval and application tracking

## Design Goal

Separate agent infrastructure from domain-specific
business logic, allowing different applications
to reuse the same execution framework.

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