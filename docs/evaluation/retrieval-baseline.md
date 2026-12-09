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

## Semantic Retrieval Results

### Configuration

- Model: intfloat/multilingual-e5-small
- Revision: 0a1c1d9ee03224db176563ffcfbc3bbc38f35266
- Embedding dimension: 384
- Device: CPU
- Batch size: 16
- Similarity: cosine similarity
- Corpus: same frozen snapshot of 128 chunks
- Evaluation queries: 6
- Top-K: 3

### Comparison

| Method | Hit@3 | MRR@3 | P50 Latency (ms) | Build Time (s) |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 66.67% | 0.4444 | 0.057 | 0.006 |
| Embedding | 66.67% | 0.4722 | 8.318 | 2.166 |

### Findings

- Semantic retrieval improved MRR by approximately 6.25%.
- Hit@3 remained unchanged at 66.67%.
- The file-reading target improved from rank 3 to rank 2.
- Both retrievers missed the labeled execution-limit target
  for the English and Chinese benchmark queries.
- Semantic retrieval introduced additional inference latency.
- Model loading took 3.873 seconds during the benchmark.

### Validation

- 109 automated tests passed.
- Real embedding inference and vector search passed.
- Dependency integrity check passed.

These results represent a small development benchmark
rather than a general retrieval performance guarantee.