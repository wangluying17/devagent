# DevAgent Development Guidelines

## Project Goal

Build a reusable and extensible agent runtime
for autonomous task execution.

The project includes two application domains:

- coding agent for software engineering automation
- career agent for job matching and application assistance

## Core Design Principles

- separate agent runtime from business logic
- keep model providers interchangeable
- implement a unified tool interface
- support dynamic tool and skill discovery
- prioritize reliability, security and extensibility
- evaluate performance through reproducible experiments
- never fabricate personal information
- require human approval before external submissions
- never commit private profiles or credentials

## Coding Standards

- use python 3.11 or above
- use descriptive lowercase variable names
- write code comments in lowercase english
- use type hints where appropriate
- keep functions small and focused
- separate business logic from infrastructure
- avoid unnecessary dependencies

## Architecture

- implement the core agent loop independently
- keep model providers interchangeable
- separate tools from the agent runtime
- use structured data for tool calls
- introduce frameworks only when necessary

## Security

- never hardcode API keys
- never commit secrets to github
- restrict file access to the workspace
- do not execute arbitrary host shell commands
- require approval for sensitive operations

## Testing

- write unit tests for core modules
- test both normal and failure cases
- run pytest before committing changes
- never fabricate evaluation results

## Development Workflow

- implement one module at a time
- explain important design decisions
- avoid unrelated code changes
- update documentation when behaviour changes
- keep commits small and meaningful
