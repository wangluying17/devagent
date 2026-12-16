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

Pending experimental evaluation.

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