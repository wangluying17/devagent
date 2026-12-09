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
| 1 | Pending | Pending | Pending |
| 2 | Pending | Pending | Pending |
| 3 | Pending | Pending | Pending |
| 4 | Pending | Pending | Pending |
| 5 | Pending | Pending | Pending |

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