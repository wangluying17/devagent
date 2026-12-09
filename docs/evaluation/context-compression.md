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

All compressed requests remained within the
9952-token estimated input budget.

## Validation

- 148 automated tests passed.
- All compression smoke tests passed.
- Dependency integrity check passed.
- Original execution history remained unchanged.
- Tool-call pairing and recent results were preserved.

## Integrity Checks

- Original execution history remains unchanged.
- System and user messages are preserved.
- Assistant tool-call messages are preserved.
- Tool call identifiers remain unchanged.
- Recent tool results remain complete.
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