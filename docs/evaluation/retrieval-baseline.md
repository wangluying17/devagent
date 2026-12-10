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

This is a frozen development corpus, not a general-purpose retrieval
benchmark. Hit@3 denotes whether at least one labeled target appears in
the first three results; it should not be relabeled as general Recall@3.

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

## Hybrid Retrieval Results

### Configuration

- Corpus: 26 files and 128 chunks
- Evaluation queries: 6
- Top-K: 3
- Candidate-K: 10
- RRF-K: 60
- Fusion weights: equal
- Deduplication: chunk ID

### Comparison

| Method | Hit@3 | MRR@3 | P50 Latency (ms) | Build Time (s) |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 66.67% | 0.4444 | 0.064 | 0.006 |
| Embedding | 66.67% | 0.4722 | 8.363 | 1.921 |
| Hybrid | 83.33% | 0.5278 | 8.156 | 1.926 |

### Findings

- Hybrid retrieval increased Hit@3 by 16.67 percentage points.
- MRR@3 improved by 18.75% relative to BM25.
- The number of successfully retrieved targets increased from 4 to 5.
- Agent.run was ranked fourth by both individual retrievers
  but reached third place after reciprocal rank fusion.
- The Chinese execution-limit query missed its labeled target in BM25,
  embedding and hybrid retrieval alike.
- Multiple chunks from the same symbol may occupy retrieval slots.

### Validation

- 121 automated tests passed.
- Real hybrid retrieval smoke tests passed.
- Dependency integrity check passed.

### Limitations

The benchmark contains only six development queries.
The results do not establish general retrieval performance.

Latency measurements are based on a small number of queries
and should not be interpreted as statistically robust estimates.

## Context Budget Evaluation

### Configuration

- Corpus: 26 files and 128 chunks
- Evaluation queries: 6
- Retrieval method: BM25 + Embedding + RRF
- Retrieved candidates: 10
- Total token budget: 12000
- Reserved output tokens: 2048
- Maximum context tokens: 3500
- Maximum selected chunks: 8
- Maximum chunks per symbol: 2

### Results

| Metric | Baseline | Budget Managed |
| --- | ---: | ---: |
| Mean estimated input tokens | 5292.83 | 3866.33 |
| Target coverage | 5/6 | 5/6 |
| Target coverage rate | 83.33% | 83.33% |

Estimated input reduction: 26.95%.

### Findings

- Context selection reduced estimated input length.
- All five previously retrieved target symbols were retained.
- Diversity-aware selection reduced redundant evidence.
- Oversized mandatory input was successfully rejected.
- The Chinese execution-limit query remained unsuccessful.

### Validation

- 136 automated tests passed.
- Context budgeting smoke tests passed.
- Dependency integrity check passed.

### Limitations

Token counts are based on a UTF-8 estimator rather
than actual model API usage.

Target coverage is measured at symbol level and does
not establish final task accuracy or evidence completeness.
