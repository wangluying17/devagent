# Context Compression Evaluation

## Configuration

- Compression strategy: structured tool result compaction
- Total token budget: 12000
- Reserved output tokens: 2048
- Input budget: 9952
- Protected recent tool rounds: 1
- Initial preview length: 256 characters
- Fallback: metadata-only compaction
- Evaluation: five simulated agent tool-call rounds

## Results

| Round | Original Estimated Tokens | Compressed Estimated Tokens | Reduction |
| --- | ---: | ---: | ---: |
| 1 | 5141 | 5141 | 0.00% |
| 2 | 10026 | 5562 | 44.52% |
| 3 | 14911 | 5984 | 59.87% |
| 4 | 19796 | 6405 | 67.64% |
| 5 | 24681 | 6827 | 72.34% |

The estimated cumulative input decreased from
74555 to 29919 tokens across five simulated rounds.
That is a 59.87% cumulative estimated reduction; the 59.87% in the
third table row is also that round's reduction, a separate quantity.

All compressed requests remained within the
9952-token estimated input budget.

## Validation

- 148 automated tests passed.
- All compression smoke tests passed.
- Dependency integrity check passed.
- Original execution history remained unchanged.
- Tool-call pairing and recent results were preserved.

## Runtime behavior

The runtime first compacts older tool results while protecting the
most recent tool round. If the request still exceeds the input budget,
it removes initially retrieved evidence, starting with the lowest-ranked
chunks. As a last resort, it can compact recent tool results as well.
Compacted records identify omitted content and retain a hash; a model
can request a smaller numbered file range when it needs more detail.
If mandatory messages and tool-call arguments still exceed the budget,
the request is rejected before another model call.

Failed executions report available completed-round metrics separately
from successful-task totals. API usage is reported only where a response
provided it, and partial totals do not represent the cost of the full task.
The tool-enabled rounds include the current round and remaining rounds in their
system instructions. The final permitted round builds a separate request with
only system and user messages, without tool schemas, tool choice, or protocol
history. It selects recorded successful tool evidence and initial retrieval
evidence under the same input budget; source paths and actual line numbers are
kept. Identical overlapping lines are deduplicated, conflicting versions are
marked, and contiguous lines are represented compactly. Selection considers
query terms, code structure, source and position diversity, token cost and
recency. Omitted records are counted.
Evidence is explicitly untrusted. If the mandatory input is too large, the
request is rejected. If a provider nevertheless requests tools, returns an
empty response, or returns DSML tool-protocol tags, the runtime rejects it.
A returned answer is not a task-quality verdict.

History compression and initial evidence eviction remain separate metrics.
Finalization reports its net estimated token difference relative to an
uncompressed history request as a separate metric; the net can be negative
when the final instructions and evidence representation add overhead.

Ranged file reads return numbered complete lines and a header with requested
and returned ranges, truncation and continuation. Ranges over 100 lines are
shortened automatically, as are results over 4000 bytes; a single line that
cannot fit is rejected. The full-file interface and 20000-byte limit remain.

The CLI prints tool-call diagnostics to stderr on successful and failed
executions. These include safe relative paths, line ranges, result status
and serialized byte length, prior duplicate count, and per-round compaction
and evidence eviction counts. Raw tool arguments and results are excluded;
paths that cannot pass the conservative filter are omitted. The local MCP
filesystem server suppresses routine request logs but retains warnings and
errors.

Finalization evidence diagnostics report selection counts, estimated token
cost and sanitized source ranges, including duplicate and budget-limit reasons.
They do not print evidence content; paths failing the conservative filter are
shown as unavailable. Candidate counts are post-split segments, including
deduplicated segments; selected estimated tokens sum the individually
serialized evidence records and do not include the base prompt. Final input
tokens measure the complete request. These diagnostics describe selection,
not answer quality.

## Integrity Checks for This Evaluation

- Original execution history remains unchanged.
- System and user messages are preserved.
- Assistant tool-call messages are preserved.
- Tool call identifiers remain unchanged.
- Recent tool results remained complete in this evaluation.
- Compacted results explicitly indicate omitted content.
- Uncompressible oversized requests are rejected.

## Limitations

The benchmark uses synthetic tool outputs and estimated
token counts.

It does not measure actual API billing, task success,
information retention quality, or production latency.

Raw execution history remains in memory.

The current implementation does not perform semantic
summarization or persistent memory storage.

## Other evaluation stages

| Stage | Measurement | Result |
| --- | --- | --- |
| Frozen retrieval-budget experiment | Initial estimated input | 5292.83 → 3866.33; 26.95% lower |
| Same-order local MCP replay | Source line coverage | 174/348 (50.00%) → 264/348 (75.86%) |
| Same-order local MCP replay | Three key lines | 0/3 → 3/3 |
| Final real API Runtime regression | Cumulative estimated raw → model input | 112052 → 70763; 41289 (36.85%) lower |

The first measurement is from the six-query frozen corpus described in
`retrieval-baseline.md`. The local replay used the recorded Hybrid tool
read order with a fake provider and fake embeddings; it is not a recovered
original API request. The real Runtime measurement is from the later
`fix-231.zjeny3/hybrid_metrics.txt` run and combines history compression,
evidence eviction and finalization; it is not an API token or cost saving.
The real run reported 36135 prompt tokens and 38028 total API tokens, with
no comparable same-run uncompressed actual API token baseline.
