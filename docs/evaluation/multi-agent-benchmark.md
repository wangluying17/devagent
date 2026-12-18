# Single-Agent vs Multi-Agent Coding Benchmark

## Objective

Evaluate the quality, reliability, latency, and model usage
of single-agent and multi-agent coding repair.

## Experimental Setup

Both architectures use the same benchmark tasks, model
configuration, structured proposal format, repair attempt
limit, approval policy, Docker sandbox, and holdout tests.

The single-agent workflow generates source proposals directly.

The multi-agent workflow separates planning, proposal
generation, candidate review, and test-result analysis.

The execution order of the two architectures alternates
between task-trial pairs.

## Metrics

- independently verified repair rate
- public test verification rate
- detected regression rate
- repair attempts and applied patches
- provider invocation attempts
- actual API token usage and usage coverage
- tokens consumed per verified repair
- model execution time
- human approval time
- end-to-end execution time
- reviewer rejection count
- model call budget denial count

## Verification

A repair is considered verified only when public tests and
independent holdout tests pass through the existing sandbox
verification pipeline.

A model review or tester analysis cannot replace actual test
execution or human approval.

## Limitations

Scripted reference responses verify the evaluation harness.
They do not measure real model performance.

The comparison uses equal repair attempt limits, not equal
model invocation budgets. Multi-agent coordination may require
additional model calls.

Approval denial and incomplete usage are preserved explicitly.
Missing token values are never replaced with zero.

End-to-end latency includes human approval time. Model execution
time is reported separately.

Results on the small synthetic benchmark do not establish
general software engineering repair performance.

The multi-agent repair pipeline remains sequential. The
independent parallel orchestration engine is not evaluated
as part of this repair comparison.

## Results

Pending experimental execution.

### Follow-up Experiment: nullable_mean

A separate follow-up experiment was conducted for
nullable_mean after the single-agent patch approval
was denied in the original experiment.

| Metric | Single-Agent | Multi-Agent |
|---|---:|---:|
| Independently verified repair | Yes | Yes |
| Provider invocation attempts | 1 | 4 |
| Actual API tokens | 588 | 3527 |
| End-to-end latency (s) | 6.81 | 11.48 |
| Repair attempts | 1 | 1 |
| Detected regressions | 0 | 0 |

Both architectures produced the same correct source
modification and passed public and independent holdout
tests.

Across the original and follow-up experiments, both
architectures demonstrated at least one verified repair
for each of the six distinct benchmark tasks.

The original approval denial remains part of the original
experimental records. The follow-up results are reported
separately and do not replace those records.

The results suggest that multi-agent coordination adds
substantial overhead on simple repair tasks, without
demonstrating a measurable repair-quality advantage
on this benchmark.