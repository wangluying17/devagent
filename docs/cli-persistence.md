# Persistent CLI and Session Management

## Overview

DevAgent supports explicit, opt-in persistent execution
through the `state` command namespace.

The original CLI remains available for nonpersistent
execution.

Persistent execution stores sessions, runs, execution
events, checkpoints, model responses, tool results,
retrieval evidence and execution metrics.

## Start a Persistent Run

```bash
devagent state run "Inspect calculator.py" \
  --workspace examples/calculator \
  --state-db "$HOME/.devagent/state.db" \
  --allow-sensitive
```

The state database must be outside the workspace.

Persistence is disabled unless explicitly requested.

## MCP and Context Engineering

```bash
devagent state run "Find the bug in calculator.py" \
  --workspace examples/calculator \
  --state-db "$HOME/.devagent/state.db" \
  --allow-sensitive \
  --mcp \
  --retrieval bm25 \
  --token-budget 12000 \
  --skill bug-fixer
```

## List Sessions

```bash
devagent state sessions \
  --state-db "$HOME/.devagent/state.db"
```

## List Runs

```bash
devagent state runs SESSION_ID \
  --state-db "$HOME/.devagent/state.db"
```

## Reuse a Session

```bash
devagent state run "Review the calculator implementation" \
  --workspace examples/calculator \
  --state-db "$HOME/.devagent/state.db" \
  --session-id SESSION_ID \
  --allow-sensitive
```

Session reuse groups independent runs.

It does not automatically inject previous conversations
or previous task results into new model requests.

## Inspect Execution State

```bash
devagent state inspect RUN_ID \
  --state-db "$HOME/.devagent/state.db"
```

The inspection command reports execution metadata,
checkpoint boundaries and known recovery blockers.

It does not authorize execution or independently
establish executor or external-operation quiescence.

When preliminary recovery checks pass, inspection may
provide an incomplete approval template.

## Read a Completed Answer

```bash
devagent state answer RUN_ID \
  --state-db "$HOME/.devagent/state.db"
```

This command reads the committed final answer without
invoking an LLM.

## Resume an Interrupted Run

1. Inspect the run.
2. Establish that the previous executor has stopped.
3. Verify that external operations have stopped and
   uncertain side effects have been reconciled.
4. Complete the approval template using actual evidence.
5. Submit the approval file before its expiration.

```bash
devagent state resume RUN_ID \
  --state-db "$HOME/.devagent/state.db" \
  --approval-file /path/to/approval.json \
  --allow-sensitive
```

The runtime revalidates the original configuration,
workspace content, execution history, checkpoint
integrity and database ownership before takeover.

Previously committed responses and tool results are
reused instead of replayed.

The original model-round budget is preserved.

Unknown external outcomes are not automatically retried.

## Privacy and Security

The database contains sensitive execution data and
is not encrypted by DevAgent.

Never commit state databases, approval files, API keys,
private prompts or personal workspace contents.

Metadata query commands do not load provider credentials
or invoke external models.

Query commands open the existing SQLite database through
the current store implementation. They do not mutate
domain records, but are not filesystem-level read-only.

Persistent CLI model requests disable SDK automatic retries.

The persistent CLI currently supports the official
DeepSeek API endpoint and supported read-only
filesystem tools.

Database fencing cannot stop external processes.

Approval references are trusted operator assertions,
not independently authenticated evidence.

Workspace fingerprints are scoped and non-atomic.

Exactly-once external execution is not guaranteed.