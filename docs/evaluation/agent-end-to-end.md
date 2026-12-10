# End-to-End Agent Evaluation

## Objectives and scope

Evaluate a bounded agent runtime on read-only calculator review, runtime
analysis and evidence-based career matching. Process exit, token telemetry
and answer quality are separate outcomes. Historical quality labels were
not filled in; exit code 0 does not mean an answer passed review.

The historical evaluation used local MCP filesystem tools, a maximum of
eight model rounds, and a 12000-token estimated total budget where context
management was enabled, including 2048 reserved for output. Calculator used
the code-reviewer skill, career used job-matcher, and runtime had no skill.
The script used three workspaces and stored answers and stderr separately.
Baseline disabled the context engine; budget-only enabled budget control;
BM25 and Hybrid added lexical retrieval or BM25/embedding RRF retrieval.

Acceptance checks were: identify the arithmetic defect and support a fix;
explain runtime termination with source evidence; and distinguish supported
candidate qualifications from missing or unverified job requirements. These
criteria are not automatically satisfied by returning text.

## Historical runs

Original CSVs and raw metrics are retained outside this repository. The
recovered CSVs were checked against their metric files: 36 runs, 29 complete
usage records and seven failures. All 36 `task_success` fields remain
unlabeled. Failed-run consumption is unavailable, not zero.

| Experiment | Mode | Exit 0 / runs | Complete usage | Prompt sum | Completion sum | Total sum | Rounds sum | Tool calls sum | Mean seconds, all runs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | Baseline | 3/3 | 3 | 23656 | 4615 | 28271 | 11 | 11 | 10.679 |
| Initial | Hybrid | 2/3 | 2 | 4852 | 2285 | 7137 | 4 | 4 | 12.307 |
| Three repeats | Baseline | 9/9 | 9 | 70948 | 13013 | 83961 | 33 | 33 | 10.117 |
| Three repeats | Hybrid | 6/9 | 6 | 14674 | 7766 | 22440 | 12 | 14 | 13.339 |
| Ablation | Baseline | 3/3 | 3 | 27323 | 4151 | 31474 | 11 | 13 | 10.551 |
| Ablation | Budget-only | 2/3 | 2 | 4969 | 2338 | 7307 | 6 | 5 | 9.945 |
| Ablation | BM25 | 2/3 | 2 | 4687 | 3106 | 7793 | 5 | 5 | 7.539 |
| Ablation | Hybrid | 2/3 | 2 | 4899 | 2595 | 7494 | 4 | 5 | 13.942 |

Token, round and tool sums use complete successful measurements only;
latency averages include failed runs. These rows have different task
coverage and must not be compared as whole-suite cost totals. The standalone
`scripts/summarize_eval.py` can report per-task/trial details, metric sample
sizes and same-task/trial pairings from recovered CSVs.

## Matched comparisons and ablation

Pairs require identical task and trial and complete actual usage for both
modes. In all the following comparisons Runtime failed in the non-baseline
mode, so the eligible pairs are calculator and career only.

| Experiment | Comparison | Complete pairs / planned | Baseline prompt | Other prompt | Baseline total | Other total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Initial | Hybrid | 2/3 | 4977 | 4852 | 7979 | 7137 |
| Three repeats | Hybrid | 6/9 | 14896 | 14674 | 22738 | 22440 |
| Ablation | Budget-only | 2/3 | 4954 | 4969 | 7452 | 7307 |
| Ablation | BM25 | 2/3 | 4954 | 4687 | 7452 | 7793 |
| Ablation | Hybrid | 2/3 | 4954 | 4899 | 7452 | 7494 |

These incomplete comparisons do not establish overall savings or accuracy.
In the three-repeat experiment the Hybrid Runtime task failed in all three
trials, while Baseline Runtime completed all three. In the ablation Runtime
failed in each enabled mode, while Baseline completed. No failure's missing
API cost is imputed.

## Failure analysis and reliability work

The original usage-coverage parser did not accept the CLI's `rounds` suffix;
the raw successful logs contained actual usage, but CSV totals were blank.
Recovery uses those logs only for successful runs with complete coverage.
The historical Runtime context-enabled runs ended as `ExceptionGroup` with
no recorded inner traceback; an offline fake-provider/MCP reproduction
demonstrated a protected recent tool result exceeding the context budget.
Subsequent real development tests separately exposed maximum-round exhaustion,
DSML-like protocol text in final content, and overlong read ranges. These
later observations should not be attributed as proven inner causes of every
historical failure.

Reliability changes add budget-aware compaction and evidence eviction,
partial failure metrics, safe diagnostics, range-limited file reading,
DSML validation and a final request with only system/user messages. An
offline same-order MCP replay found the relevant runtime source lines in
raw tool results but not in its initial final request; coverage changed from
174/348 to 264/348 lines, and three chosen termination lines from 0/3 to 3/3.
The replay used fake model responses and fake embeddings, not the original
model request. See `context-compression.md` for estimated-token methodology.

## Later real regression runs

Different development revisions are deliberately not pooled. The
`fix-226.vIWIr2` artifacts contain completed Runtime answers and metrics:

| Mode | Rounds | Tool calls | Prompt | Completion | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Budget-only | 8 | 12 | 28552 | 1765 | 30317 |
| BM25 | 8 | 10 | 35571 | 2067 | 37638 |
| Hybrid | 8 | 14 | 35289 | 2143 | 37432 |

The later `fix-231.zjeny3` artifacts report these three tasks:

| Task | Rounds | Tool calls | Prompt | Completion | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Runtime | 8 | 14 | 36135 | 1893 | 38028 |
| Calculator | 2 | 2 | 2436 | 1035 | 3471 |
| Career | 2 | 3 | 3547 | 1775 | 5322 |
| Sum | 12 | 19 | 42118 | 4703 | 46821 |

All listed tool diagnostics report success; every reported round was within
the 9952 estimated input limit and usage coverage was complete. The user
reported all three executions exited normally; the directory contains one
`exit_code.txt` with `0`, rather than separate exit-code artifacts for each
task. No DSML protocol tags were found in the saved answers.

Manual review found that Runtime identified the final-round tool guard and
`MaxStepsExceeded` raise but omitted the early-return mechanism. Calculator
identified the subtraction defect and suggested addition, but included
incorrect extra claims about strings and identical-operand tests. Career
identified relevant retrieval skills and unverified deployment/orchestration
experience, but sometimes described unverified experience as absent. These
are core-function checks with substantive qualifications, not fully correct
answers or statistically representative quality measurements.

## Limitations and next steps

The historical comparison contains only three tasks and up to three repeats;
all quality labels remain unknown, failed usage is missing, and models and
code changed between later experiments. Each later task was run once. The
token budget and savings are estimates, not measured API billing reduction.
Evidence selection can still omit relevant lines and cannot guarantee that a
model uses or interprets selected evidence correctly. More labeled tasks,
repeated same-version trials and manual citation verification are needed
before claiming general performance or cost improvements.
