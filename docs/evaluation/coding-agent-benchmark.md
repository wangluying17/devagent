# Coding Agent Benchmark

## Objective

Evaluate DevAgent's ability to repair bounded Python
software defects using model-generated patches, human
approval, isolated test execution, and regression
verification.

## Dataset

The benchmark contains six curated synthetic defect tasks:

| Task | Defect category |
| --- | --- |
| addition | incorrect operator |
| stable_unique | ordering |
| clamp | boundary handling |
| binary_search | search logic |
| nullable_mean | missing-value handling |
| chunking | off-by-one |

Each task includes:

- A buggy source implementation.
- A natural-language repair task.
- Two public tests.
- Four independent holdout tests.
- A reference implementation for scripted validation.

## Evaluation modes

### Scripted

Uses deterministic reference implementations to validate
the benchmark harness.

Scripted results do not represent model-generated repair
performance.

### Live

Uses the configured DevAgent model to generate repair
proposals. All patch and test operations require human
approval.

Each trial starts with a fresh temporary workspace.

Live runs can select `--proposal-format diff` for model-generated unified
diffs or `--proposal-format structured` for a single JSON object containing an
allowed path and the complete proposed source. In structured mode DevAgent
generates the unified diff deterministically from the provided source snapshot;
the resulting diff still requires the same validation and human approval.
Reports identify both execution mode and proposal format. Scripted reference
solutions are a harness check, not a real-model structured evaluation.

## Verification criteria

A verified repair must satisfy all of the following:

- The baseline reproduces a test failure.
- The public regression suite passes.
- The public test source remains unchanged.
- The public test case set remains unchanged.
- No previously passing test regresses.
- The sandbox image remains consistent.
- Independent holdout tests pass.

Holdout tests are not included in the repair prompt and
are executed in a separate temporary workspace.

## Metrics

- Public repair rate.
- Verified repair rate.
- Detected regression rate.
- Model proposal attempts.
- Applied patches.
- End-to-end wall-clock duration.
- Human approval duration.
- API usage coverage.
- Known API token consumption.
- Complete actual API token consumption.

Missing usage is represented as unknown, not zero.

## Results

The first live-model evaluation reported the following results. These
measurements describe the original implementation before the invalid-patch
feedback change; they are not a post-fix evaluation.

| Metric | First live evaluation |
| --- | ---: |
| Verified repair rate | 5/6 (83.33%) |
| Invalid patch | 1/6 |
| Actual API tokens | 4,562 |
| Detected regression rate | 0% |
| Mean end-to-end elapsed time | 8.28 seconds |

The binary search proposal failed before application because its unified
diff hunk declared `@@ -2,11 +2,13 @@`, while its content required
`@@ -2,15 +2,17 @@`. This was recorded as an invalid patch, not a verified
repair.

The repair loop now checks hunk header syntax and declared line counts before
requesting patch approval or applying a patch. If this check fails, the error
is included in the next proposal request, provided that the existing
`max_attempts` proposal budget has not been exhausted. Exhaustion returns an
invalid-patch result; unauthorized paths and other non-retryable proposal
errors stop immediately. The original baseline is not rerun for this retry,
and the model's diff is not silently corrected or automatically approved.

The user reported a second live-model evaluation after adding format feedback
and bounded retry. The two runs used the original diff proposal format; the
results are reported separately rather than combined:

| Metric | Before format retry | With format retry |
| --- | ---: | ---: |
| Verified repair rate | 5/6 (83.33%) | 5/6 (83.33%) |
| Model proposal attempts | 6 | 9 |
| Actual API tokens | 4,562 | 7,878 |
| Mean end-to-end elapsed time | 8.282957 s | 11.839995 s |
| Detected regression rate | 0% | 0% |

Binary search still failed during hunk validation or patch context matching.
The second run consumed approximately 72.7% more tokens without improving its
verified repair rate. These are two small runs, not evidence of a general cost
or quality difference. They motivated trying structured source proposals to
avoid having the model count hunk lines. The subsequent structured-mode
results are reported in the final ablation below.

## Limitations

This benchmark uses small synthetic Python tasks and does
not establish performance on large real-world repositories.

Passing the holdout suite does not prove complete program
correctness.

The binary search task checks functional behavior but does
not independently verify asymptotic time complexity.

The test reporting mechanism does not provide authenticated
evidence against adversarial repository code.

Elapsed time includes human interaction and sandbox
execution. Model subprocess duration includes CLI overhead.

Model usage depends on successful extraction of provider
metrics from CLI output.

A complete-source proposal may use more output tokens and may alter code
beyond the necessary repair. Strict path checks, patch validation, approval and
independent holdout tests remain necessary; deterministic diff generation does
not guarantee that the proposed source is correct or minimal.

## Final ablation results

| Metric | Direct Diff | Diff + Retry | Structured |
| --- | ---: | ---: | ---: |
| Verified repairs | 5/6 | 5/6 | 6/6 |
| Verified repair rate | 83.33% | 83.33% | 100% |
| Invalid patch failures | 1 | 1 | 0 |
| Model proposal attempts | 6 | 9 | 6 |
| Actual API tokens | 4562 | 7878 | 4462 |
| Mean elapsed seconds | 8.28 | 11.84 | 8.47 |
| Detected regressions | 0 | 0 | 0 |

Structured source proposals separate model reasoning
from deterministic unified diff generation.

Compared with diff generation plus format retries,
structured proposals reduced observed API token
consumption by 43.36% while improving the verified
repair rate from 83.33% to 100% in the final six-task run.

An earlier structured experiment passed all six public
test suites, but two holdout executions were denied
during human approval. Its verified result was 4/6.
This experiment is retained separately.

Across both full structured experiments, all twelve
public repair validations passed, while ten runs
completed independent holdout verification.

These results are based on a small synthetic benchmark
with limited repeated trials. They do not establish
general repair performance on real-world repositories.
