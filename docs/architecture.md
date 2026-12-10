# DevAgent Architecture

DevAgent separates model inference, agent execution, tools, context management,
and task-specific skills. Its present applications are read-only coding review
and career matching examples, not full autonomous coding or application systems.

## Execution architecture

```mermaid
flowchart LR
    U[User task] --> H[CLI and harness]
    H --> S[Optional skill selection]
    S --> C[Context engine]
    C --> A[Agent loop]
    A --> P[Model provider]
    P --> A
    A --> R[Tool registry / adapter]
    R --> L[Local tools]
    R --> M[MCP client and server]
    L --> W[Workspace]
    M --> W
    R --> A
```

The harness validates the workspace, resolves an optional trusted skill,
composes the system prompt and selects local or MCP tool execution. The agent
depends on provider and tool-executor protocols; DeepSeek is the current
concrete provider. MCP mode keeps its stdio session open while the synchronous
agent runs in an AnyIO worker, bridging validated tool calls to the event loop.
The CLI exposes only the explicitly allowed filesystem MCP tools.

## Context and execution flow

1. Initialize the original system/user messages and tool schemas. When
   retrieval is enabled, the context engine indexes the workspace and retrieves
   evidence with BM25, embedding, or hybrid RRF. Budget-only mode skips
   indexing. The budget manager selects chunks within an estimated input budget.
2. Keep a complete raw execution history in memory. For each ordinary model
   round, create a separate request with current step guidance, selected
   initial evidence and the execution history. Tool outputs are untrusted data.
3. Check estimated input against the total budget less output reservation.
   Compression replaces eligible older tool results with marked metadata and
   previews without changing the raw history or tool-call identifiers. If
   needed, initial evidence is evicted; recent results can be compacted as a
   last resort. Uncompressible mandatory input raises a budget exception.
4. A valid answer may end the task early. The last allowed round instead builds
   an independent finalization context from successful raw tool results and
   selected initial evidence. It sends only system/user messages, without
   tool schemas or tool-call history. Source lines are deduplicated by path,
   line and content; conflicts are marked. Compact contiguous ranges are
   prioritized by query terms, structure, coverage, source, recency and cost.
   The request reports omitted evidence and treats all evidence as untrusted.
5. The loop rejects empty answers, DSML tool-protocol markup in final text,
   and a structured tool request on the last permitted round. The bounded
   `max_steps` loop and explicit exhaustion exception prevent extra rounds.
   A normal return indicates execution completion, not verified task quality.

The default configured total is 12,000 estimated tokens with 2,048 reserved
for output when a context engine is enabled, yielding a 9,952 estimated input
limit. The estimator is not a tokenizer or billing measurement. Baseline mode
does not apply this limit to ordinary rounds; its independent finalization
request is budgeted. Embedding and hybrid require optional dependencies and a
cached model for offline use.

## Tools and trust boundaries

The filesystem tools expose supported files inside the workspace, reject
absolute and parent paths, hidden paths and symlinks, and cap full-file size.
Range reads preserve line numbers, cap returned lines and bytes, and indicate
truncation and continuation. Local calls use Pydantic validation; the MCP
adapter validates discovered JSON schemas, namespaces tools and normalizes
results. Only reviewed skills and trusted MCP servers should be loaded.

These are application-level controls, **not an operating-system sandbox**.
An MCP server is a separate process and its access is not constrained by the
client's workspace checks. Skills cannot authorize new tool permissions. No
external submission mechanism is provided by the current examples.

## Observability and failure handling

The provider records API usage separately from assistant messages when a
complete response supplies it. Per-round metrics distinguish estimated history
compression, evidence eviction and net finalization savings. These estimates
are not actual API costs. Tool diagnostics report filtered metadata, not source
contents or raw arguments; finalization diagnostics report selected and
omitted ranges and estimated costs.

The harness snapshots partial execution on failure, retaining attempted and
completed rounds, completed tool calls and available usage. The CLI unwraps
nested exception groups and reports safe error types; missing usage is not
invented. Response and evidence quality still need independent review.

## Current limitations and future work

- The CLI currently uses a single filesystem MCP server over stdio and
  deterministic single-skill keyword routing.
- Retrieval and finalization ranking are heuristics; selected evidence can be
  incomplete and the model can still produce incorrect claims or citations.
- There is no persistent task state, checkpoint recovery, independent answer
  verification, multimodal MCP result handling or OS-level execution sandbox.
- Memory, fuller coding/career workflows, broader orchestration and evaluation
  infrastructure remain future work.

Offline tests use fake model providers and embeddings and include real local
MCP subprocess integration. Real API experiments are separately reported in
the evaluation documents and are not run by the offline test suite.
