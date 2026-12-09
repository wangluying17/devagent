# Retrieval Evaluation Baseline

## Evaluation Configuration

- Corpus: DevAgent source code
- Indexed files: 26
- Code chunks: 128
- Index issues: 0
- Index truncated: False
- Evaluation queries: 6
- Top-K: 3
- Chunking: AST-based, maximum 60 lines

## BM25 Configuration

- k1: 1.2
- b: 0.75
- Code-aware tokenization
- In-memory inverted index
- Metadata and source code indexing

## Baseline Results

| Metric | Result |
| --- | ---: |
| Hit@3 | 66.67% |
| MRR@3 | 0.4444 |
| Hit count | 4/6 |

## Query-Level Results

| Query | Target | Rank |
| --- | --- | ---: |
| Maximum model rounds | Agent.run | Miss |
| MCP tool discovery | MCPConnection.list_tools | 1 |
| MCP argument validation | UnifiedToolRegistry.execute | 1 |
| Skill selection | SkillSelector.select | 3 |
| Workspace file reading | FileSystemTools.read_file | 3 |
| Chinese execution-limit query | Agent.run | Miss |

## Observations

- Exact identifier queries generally perform well.
- Related functions may rank above the labeled target.
- Chinese queries without overlapping English terms
  are difficult for lexical retrieval.
- Semantic retrieval should be evaluated on the same
  corpus and query set.

## Limitations

The evaluation contains only six development queries
with a single labeled target symbol per query.

These results are preliminary and should not be treated
as evidence of general retrieval performance.