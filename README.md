# DevAgent

An extensible agent runtime for autonomous task execution,
powered by MCP, dynamic skills, and a custom agent harness.

[![CI](https://github.com/wangluying17/devagent/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/wangluying17/devagent/actions/workflows/ci.yml)

## Overview

DevAgent is an open-source agent execution framework that
separates model inference, task orchestration, tool execution,
context management, and domain-specific skills.

The project aims to provide reusable infrastructure for
multiple agent applications, including:

- Coding Agent: software engineering automation
- Career Agent: job matching and application assistance

Both applications support read-only analysis through a
shared agent runtime. The coding agent also supports
bounded, approval-gated Python repair.

## Features

### Core Agent Runtime

- Provider-independent model interface
- DeepSeek API integration
- Custom autonomous multi-step execution loop
- Function calling and structured tool feedback
- Configurable execution budgets
- Tool execution history
- Dependency injection and protocol-based abstraction

### MCP Integration

- Custom filesystem MCP server
- Reusable configuration-driven MCP client
- Standard stdio communication
- Dynamic tool discovery and pagination
- Connection lifecycle management
- Request timeout configuration

### Unified Tool Execution

- Local and MCP tool adapters
- MCP-to-function-calling schema transformation
- Namespaced tool registration
- Tool collision detection
- Explicit tool allowlists
- Pydantic and JSON Schema validation
- Synchronous-to-asynchronous thread bridging
- Structured tool result normalization

### Dynamic Skills Engine

- SKILL.md-based skill definitions
- YAML metadata validation
- Dynamic skill discovery
- Progressive disclosure of skill instructions
- Multilingual keyword-based routing
- Explicit and automatic skill activation
- Ambiguous routing fallback

### Agent Harness

- Unified task orchestration
- System prompt composition
- Local and MCP execution modes
- Shared coding and career analysis workflows
- Task-level resource lifecycle management

### Context Engineering

- AST-based repository indexing and code-aware BM25 retrieval
- Optional embedding retrieval and hybrid retrieval using reciprocal rank fusion (RRF)
- Estimated context budgets, history compression, and dynamic evidence eviction
- Independent finalization context with range-aware deduplication and coverage-aware selection
- Graceful bounded file-range reads with continuation metadata
- Execution-failure diagnostics, partial metrics, and actual API usage tracking when available

## Architecture

```mermaid
flowchart TD
    U[User Task] --> CLI[CLI]
    CLI --> H[Agent Harness]
    H --> S[Skills Engine]
    S --> D[Skill Discovery]
    D --> R[Skill Routing]
    R --> ACT[Skill Activation]
    ACT --> P[Prompt Composition]
    P --> CE[Context Engine]
    CE --> A[Agent Runtime]
    H --> A
    A <--> L[Model Provider]
    A <--> T[Unified Tool Adapter]
    T --> LT[Local Tools]
    T --> MC[MCP Client]
    MC <--> MS[MCP Server]
    LT --> W[Workspace]
    MS --> W
```

## Installation

Requirements:

- Python 3.11 or later
- A DeepSeek API key for real model execution

```bash
git clone https://github.com/wangluying17/devagent.git
cd devagent

python3 -m venv .venv
source .venv/bin/activate

python -m pip install -e ".[dev]"
```

Embedding and hybrid retrieval additionally require the optional semantic
dependencies: `python -m pip install -e ".[dev,semantic]"`. They use the
pinned `intfloat/multilingual-e5-small` model revision in
`src/devagent/context/embeddings.py`. The first use may download model files;
for offline operation, pre-populate the Hugging Face cache and set
`HF_HUB_OFFLINE=1`. Missing dependencies or an incomplete cache prevent
semantic modes from running offline. BM25 and budget-only do not load this model.

## Configuration

```bash
cp .env.example .env
```

Configure your DeepSeek API key in `.env`.

Never commit API keys, private credentials, or personal data.
## Persistent Execution and Recovery

DevAgent v0.4.0 introduces an opt-in persistent execution
runtime with SQLite-backed state management and
checkpoint-based task recovery.

### Core capabilities

- Persistent sessions and execution runs
- Explicit execution state machine
- Transactional event logging
- Integrity-checked execution checkpoints
- Model and tool invocation tracking
- Preservation of model-round budgets and token usage
- Lease renewal and database-level fencing
- Approval-based ownership takeover
- Recovery from supported execution boundaries
- Session inspection and committed answer retrieval

Previously committed model responses and tool results
are restored rather than automatically replayed.

Unknown external operation outcomes require manual
reconciliation.

### Persistent execution

```bash
devagent state run "Find the bug in calculator.py" \
  --workspace examples/calculator \
  --state-db "$HOME/.devagent/state.db" \
  --allow-sensitive \
  --mcp \
  --retrieval bm25 \
  --token-budget 12000 \
  --skill bug-fixer
```

### Session and run management

```bash
devagent state sessions \
  --state-db "$HOME/.devagent/state.db"

devagent state runs SESSION_ID \
  --state-db "$HOME/.devagent/state.db"

devagent state inspect RUN_ID \
  --state-db "$HOME/.devagent/state.db"

devagent state answer RUN_ID \
  --state-db "$HOME/.devagent/state.db"
```

### Approved recovery

```bash
devagent state resume RUN_ID \
  --state-db "$HOME/.devagent/state.db" \
  --approval-file /path/to/approval.json \
  --allow-sensitive
```

Recovery validates the execution history, checkpoint,
configuration, workspace, ownership and remaining
model-round budget before continuing.

See [Persistent CLI](docs/cli-persistence.md) for
approval requirements and usage instructions.

### Reliability evaluation

The recovery engine is evaluated using:

- Transaction rollback tests
- Independent subprocess termination
- Concurrent ownership takeover
- Stale owner and approval rejection
- Checkpoint integrity validation
- Recovery-plan inspection benchmarks
- Offline runtime resumption tests

See [Recovery Evaluation](docs/evaluation/recovery-baseline.md).

### Safety boundaries

Persistence is explicitly opt-in.

Local execution databases are not encrypted by DevAgent.

Database fencing does not stop external processes or
guarantee exactly-once external execution.

Recovery approval relies on trusted operator attestations.

The persistent runtime currently supports read-only
filesystem tools.

Session grouping does not automatically provide
cross-task semantic memory.

## 持久化执行与断点恢复

v0.4.0 引入基于 SQLite 的持久化执行框架，支持
Session、Run、Event 和 Checkpoint 管理。

系统通过事务、版本 CAS、租约和 Fencing Epoch
实现数据库层面的并发控制与执行所有权管理。

任务在符合恢复条件的执行边界中断后，可以复用
已提交的模型响应和工具结果，并保留剩余执行预算。

未知外部操作结果不会被自动重试，而是要求人工核对。

持久化功能默认关闭，需要用户显式授权。
## Quick Start

Run the following commands from the DevAgent repository root.

### List Available Skills

```bash
devagent --list-skills
```

### Local Tool Execution

```bash
devagent "Find arithmetic bugs" --workspace examples/calculator
```

This baseline uses neither retrieval nor an explicit context budget during
ordinary rounds. All examples executing a task use the model API.

### Context modes

Run from the repository root; all examples after baseline enable a 12,000-token
estimated total budget including 2,048 reserved output tokens:

```bash
# baseline
devagent "Review calculator arithmetic" --workspace examples/calculator

# budget-only
devagent "Review calculator arithmetic" --workspace examples/calculator --token-budget 12000

# bm25
devagent "Review calculator arithmetic" --workspace examples/calculator --retrieval bm25 --token-budget 12000

# embedding (requires semantic dependencies and model cache)
devagent "Review calculator arithmetic" --workspace examples/calculator --retrieval embedding --token-budget 12000

# hybrid (requires semantic dependencies and model cache)
devagent "Review calculator arithmetic" --workspace examples/calculator --retrieval hybrid --token-budget 12000

# mcp, explicit skill and hybrid retrieval
devagent "Review calculator arithmetic" --workspace examples/calculator --mcp --skill code-reviewer --retrieval hybrid --token-budget 12000
```

The final model round uses a budgeted independent context even in baseline
mode. Budgets are estimates, not measured API usage or billing limits.

### MCP Tool Execution

```bash
devagent "Inspect source code" --workspace examples/calculator --mcp
```

### Explicit Skill Activation

```bash
devagent "Find arithmetic bugs" \
  --workspace examples/calculator \
  --skill code-reviewer
```

### Automatic Skill Selection

```bash
devagent "Review code and find bugs" \
  --workspace examples/calculator \
  --mcp \
  --auto-skill
```

### Career Analysis

```bash
devagent "Analyze resume and job description matching" \
  --workspace examples/career \
  --mcp \
  --auto-skill
```

The career example uses fictional candidate profiles and
job descriptions.

## Local Service Dashboard

The Compose demo builds the dashboard and starts a simulated service on
`http://127.0.0.1:8000`. It does not call a model, apply a real patch, or
run tests. Approvals in the demo are simulated and require explicit input.

```bash
docker compose --env-file /dev/null -f compose.demo.yml up --build -d
docker compose --env-file /dev/null -f compose.demo.yml down
```

If Docker Hub is unreachable, build with the official AWS Public ECR copies
of the same base images, then start the built demo:

```bash
docker compose --env-file /dev/null -f compose.demo.yml build \
  --build-arg NODE_BASE_IMAGE=public.ecr.aws/docker/library/node:22-bookworm-slim \
  --build-arg PYTHON_BASE_IMAGE=public.ecr.aws/docker/library/python:3.11-slim
docker compose --env-file /dev/null -f compose.demo.yml up -d --wait --wait-timeout 90
```

The demo container runs as a non-root user, with a read-only root filesystem,
bounded resources and no host Docker socket or real workspace mount. Task,
approval and event state is held in memory and is lost on restart.

Evaluate the simulated approval, denial and cancellation workflows through
the ASGI API after building the frontend and installing the service extra:

```bash
python scripts/eval_service.py --trials 10 --web-dist web/dist \
  --output-dir /tmp/devagent-service-evaluation
```

The output directory must not already exist. Each scenario in each trial uses
a fresh temporary workspace and service instance. `results.csv` records each
trial, including failures; `summary.json` reports simulated workflow counts,
success rate and latency statistics. Latency statistics use successful
samples only, and P95 uses the nearest-rank method. These are local ASGI
measurements: creation spans the task POST, and workflow spans that POST
through terminal-state polling, excluding subsequent SSE verification. They
are not network, browser rendering or model repair latencies.
Simulation success does not establish a real code repair or test result.

### Service Workflow Evaluation

The service layer was evaluated using 30 isolated simulated ASGI workflows,
covering approval, rejection and task cancellation.

| Metric | Result |
| --- | ---: |
| Workflow success rate | 100% (30/30) |
| Mean task creation latency | 1.072 ms |
| P95 task creation latency | 1.343 ms |
| Mean workflow latency | 3.788 ms |
| P95 workflow latency | 5.253 ms |
| Source integrity | 100% (30/30) |
| SSE replay correctness | 100% (30/30) |

Each scenario was evaluated across 10 independent trials. These measurements
represent local simulated ASGI execution without external LLM calls or human
waiting time. They do not represent real code repair latency or production
network performance. Source integrity checks compare the synthetic
`calculator.py` file before and after each workflow.

### Run the real runtime locally

To run the dashboard with the real coding runtime locally, install the
service extra, build the frontend with Node.js 22.18 or later in the 22.x
series and npm 11.21.2, and use a dedicated workspace outside the service
source and dashboard directories:

```bash
python -m pip install -e ".[service]"
cd web
npm ci --include=optional
npm run build
cd ..
export DEVAGENT_WORKSPACE_ROOT=/absolute/path/to/a/dedicated/workspace
export DEVAGENT_SERVICE_ENABLE_RUNTIME=1
read -rs DEVAGENT_SERVICE_TOKEN
export DEVAGENT_SERVICE_TOKEN
python -m devagent.service.deployment --mode runtime
```

Enter a strong token of at least 32 non-space printable ASCII characters at the
`read` prompt. Runtime requests under `/api/v1` require this Bearer Token;
the dashboard keeps it in memory and sends it in the Authorization header.
Do not place the token in a URL or commit it to the repository. The user
must also explicitly consent to sending task text, selected source and
bounded test feedback to the configured provider. Approved writes and
Docker test execution still require individual human approvals.

The service is intended for trusted local, single-user use, not production
multi-tenant deployment. Loopback binding, Origin checks and workspace path
checks do not provide operating-system isolation or prevent other local
processes from modifying files. Keep the workspace free of credentials:
the conservative approval-preview filter cannot recognize every secret.
Real runtime operations cannot be automatically rolled back or forcibly
cancelled after they start. See [Service Architecture](docs/service-architecture.md).

## Autonomous Coding Repair

DevAgent supports bounded Python code repair with
structured model proposals, deterministic patch
generation, explicit human approval, isolated Docker
test execution, and regression verification.

Build the local sandbox image:

```bash
docker build --pull=false \
  -t devagent-pytest:0.1.0 docker/pytest
```

Run a repair task:

```bash
devagent repair "Fix the incorrect addition function" \
  --workspace ./calculator \
  --editable calculator.py \
  --max-attempts 3
```

Structured source proposals are used by default.
The original unified diff proposal format remains
available through `--proposal-format diff`.

The default repair strategy is `single`. To use the
multi-agent coding workflow with a shared model call limit:

```bash
devagent repair "Fix the addition bug" --workspace ./my-project --editable calculator.py --strategy multi --max-attempts 3 --max-model-calls 10 --json
```

The coding workflow coordinates planner, coder, reviewer and
tester roles sequentially. This is distinct from the separate
read-only parallel task scheduler. Workspace writes and test
execution still require human approval; model review and tester
analysis do not replace approval or real test results.

The model call limit bounds shared provider calls, not API token
usage or monetary cost. Multi-agent tasks do not currently support
persistent recovery, automatic rollback or forced cancellation
of external calls.

In the small synthetic six-task comparison, both single-agent and
multi-agent workflows have verified repairs for all six tasks
across the original and follow-up experiments. The original
approval denial remains recorded separately. Multi-agent
coordination incurred greater overhead, and the results do not
establish an accuracy advantage. See the
[comparison report](docs/evaluation/multi-agent-benchmark.md).

### Coding Agent benchmark

In the final six-task synthetic Python benchmark,
the structured proposal approach achieved:

- 6/6 independently verified repairs.
- No detected regressions.
- One model proposal per task.
- 43.36% fewer API tokens than the diff-with-retry approach.

The benchmark is small and does not establish repair
performance on arbitrary software repositories.

Human approval is required before patch application
and sandbox execution. Repair tasks may send selected
source code and test feedback to the configured model
provider.

See [Coding Agent Benchmark](docs/evaluation/coding-agent-benchmark.md)
for the full evaluation methodology and limitations.

## Built-in Skills

| Skill | Purpose |
| --- | --- |
| code-reviewer | Evidence-based source code review |
| bug-fixer | Defect diagnosis and repair recommendations |
| job-matcher | Candidate-to-job matching analysis |

New skills can be added by creating a skill directory
containing a valid SKILL.md file.

## Project Structure

```text
devagent/
├── .github/workflows/
├── docker/
├── docs/
├── examples/
│   ├── calculator/
│   └── career/
├── scripts/
├── skills/
├── src/devagent/
│   ├── coding/
│   ├── context/
│   ├── mcp/
│   │   ├── servers/
│   │   ├── adapter.py
│   │   └── client.py
│   ├── memory/
│   ├── orchestration/
│   ├── providers/
│   ├── runtime/
│   │   ├── harness.py
│   │   └── loop.py
│   ├── service/
│   ├── skills/
│   ├── tools/
│   ├── cli.py
│   └── config.py
├── tests/
├── web/
└── pyproject.toml
```

## Testing

```bash
python -m pytest -v
python -m pip check
```

Automated tests use deterministic model responses and
fake embeddings alongside real local MCP communication without requiring
LLM API keys or model downloads.

## Evaluation snapshot

The frozen retrieval benchmark contains 26 files, 128 chunks and six queries:
BM25 achieved Hit@3 66.67% / MRR@3 0.4444, embedding 66.67% / 0.4722,
and hybrid 83.33% / 0.5278. The Chinese query missed in all three modes.
These small-sample measurements are not a general retrieval guarantee.
The synthetic history-compression experiment reduced cumulative estimated
input from 74,555 to 29,919 tokens (59.87%); estimates are not API billing.
The frozen context-selection experiment reduced mean estimated input by 26.95%.
An offline same-order MCP replay increased source-line coverage from 174/348
to 264/348. One later Runtime run reported estimated cumulative input of
112,052 before and 70,763 after context management (36.85% lower); this is
not a measurement of API cost savings. Its answer still omitted an early
termination mechanism, so it does not establish complete task accuracy.
See the [retrieval report](docs/evaluation/retrieval-baseline.md),
[compression report](docs/evaluation/context-compression.md), and
[end-to-end report](docs/evaluation/agent-end-to-end.md) for methodology and limitations.

## Continuous Integration

GitHub Actions runs dependency checks, syntax checks,
automated tests, and local smoke tests on macOS and Ubuntu
with Python 3.11. Separate Ubuntu jobs test, build and lint the
frontend and run the simulated Docker service smoke checks.

## Security and Limitations

- Workspace-restricted read-only filesystem tools.
- Explicit MCP tool allowlists.
- Structured tool argument validation.
- Trusted local skill directories.
- No automatic external submissions.
- Coding repair and sandbox execution require explicit human approval.
- Persistent execution and checkpoint recovery are opt-in.

Current filesystem restrictions are application-level
controls rather than operating-system-level isolation.

Only launch trusted MCP servers and load reviewed skills.
Do not use an untrusted repository as a skill directory.

The current skill selector uses deterministic keyword
matching rather than semantic retrieval.

## Roadmap

- [x] Phase 0: Project Initialization
- [x] Phase 1: Core Agent Runtime
- [x] Phase 2: MCP and Dynamic Skills
- [x] Phase 3: Context Engineering
- [x] Phase 4: Persistent Execution and Checkpoint Recovery
- [x] Phase 5: Coding Agent
- [x] Phase 6: Multi-Agent Orchestration
- [x] Phase 7: Local Service, Dashboard and Workflow Evaluation
- [ ] v0.7.0 Release

## License

MIT License
