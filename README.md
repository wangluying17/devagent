# DevAgent

An extensible agent runtime for bounded task execution, with a coding agent,
workspace tools, a local web dashboard and human approval for sensitive actions.

[![CI](https://github.com/wangluying17/devagent/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/wangluying17/devagent/actions/workflows/ci.yml)

## Project Overview

DevAgent separates model inference, agent execution, tools, context management
and application workflows. Its custom runtime supports read-only source and
career analysis, while the coding agent can propose bounded Python repairs for
human review and Docker-based verification. Version 0.7.0 adds a local service
and dashboard for observing and approving tasks.

The service is designed for a trusted, local, single-user environment. Its
simulated mode does not call a model or repair code; real runtime execution is
explicitly enabled and requires authorization and data-sharing consent.

## Key Features

- **Agent runtime:** a custom multi-step loop, interchangeable provider interface,
  structured function calling, execution limits and failure diagnostics.
- **Tools and skills:** local and MCP filesystem tools, tool discovery and
  allowlists, and dynamic `SKILL.md`-based routing and activation.
- **Context engineering:** AST-aware indexing, BM25, optional embeddings and
  hybrid retrieval; estimated token budgets, history compression, evidence
  eviction and a separate finalization context.
- **Persistent execution:** opt-in SQLite sessions, event logs, integrity-checked
  checkpoints, fencing and recovery at supported execution boundaries.
- **Coding agent:** structured source proposals, deterministic diffs, strict
  patch validation, explicit approvals and Docker sandbox test verification.
- **Multi-agent orchestration:** sequential planner, coder, reviewer and tester
  roles with a shared model-call budget; separate read-only parallel scheduling.
- **Local service:** FastAPI task management, bounded background execution,
  approval APIs and server-sent events (SSE), with a React dashboard.

## System Architecture

```mermaid
flowchart TD
    User[User] --> CLI[CLI]
    User --> UI[React Dashboard]
    UI --> API[FastAPI Service]
    API --> Queue[Task Manager and SSE]
    Queue --> Approvals[Human Approval API]
    Queue --> Coding[Coding Workflow]
    CLI --> Harness[Agent Harness]
    CLI --> Coding
    Harness --> Skills[Dynamic Skills]
    Harness --> Context[Retrieval and Context Budget]
    Harness --> Runtime[Agent Runtime]
    Context --> Runtime
    Runtime <--> Provider[Model Provider]
    Runtime <--> Tools[Local or MCP Tools]
    Runtime -. opt-in .-> State[SQLite State and Checkpoints]
    Coding --> Provider
    Coding --> Approvals
    Coding --> Sandbox[Docker Test Sandbox]
    Tools --> Workspace[Workspace]
    Coding --> Workspace
```

The approval API shown above applies to service-driven coding tasks. The CLI
uses its own interactive approval flow. Persistent execution is available for
supported read-only runtime tools, not for the coding workflow.

## Installation

Requirements:

- Python 3.11 or later.
- Docker for coding-agent sandbox execution and the containerized demo.
- Node.js 22.18 or later within the 22.x series and npm 11.21.2 to build the
  dashboard locally.
- A configured DeepSeek API key for real model calls; offline tests and the
  simulated service do not require one.

```bash
git clone https://github.com/wangluying17/devagent.git
cd devagent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,service]"
```

For embedding and hybrid retrieval, install the optional semantic dependencies:

```bash
python -m pip install -e ".[dev,service,semantic]"
```

The pinned embedding model may be downloaded on first use. For offline use,
pre-populate the Hugging Face cache and set `HF_HUB_OFFLINE=1`. BM25 and
budget-only modes do not load the embedding model.

To configure real model execution, copy `.env.example` to `.env` and set the
DeepSeek API key, or supply `DEEPSEEK_API_KEY` through the environment. Keep
credentials and private data out of version control.

## Quick Start

List skills without a model call:

```bash
devagent --list-skills
```

Run a read-only analysis from the repository root. This command uses the
configured model API:

```bash
devagent "Review calculator arithmetic" --workspace examples/calculator
```

Add MCP tools, BM25 retrieval and an estimated context budget:

```bash
devagent "Review calculator arithmetic" --workspace examples/calculator \
  --mcp --skill code-reviewer --retrieval bm25 --token-budget 12000
```

## CLI Usage

```bash
devagent --help
devagent repair --help
devagent state --help
```

The default analysis baseline has no retrieval or explicit budget in ordinary
rounds. `--token-budget 12000` enables an estimated total budget that includes
2,048 reserved output tokens. Available retrieval modes are `none`, `bm25`,
`embedding` and `hybrid`; embedding and hybrid require the semantic extra and
model files. Even baseline execution uses a budgeted finalization context.
Token budgets are estimates, not API billing limits.

Use `--skill NAME` for explicit selection or `--auto-skill` for automatic
routing. The built-in skills are `code-reviewer`, `bug-fixer` and `job-matcher`.
For example, the following career analysis uses fictional sample data:

```bash
devagent "Analyze resume and job description matching" \
  --workspace examples/career --mcp --auto-skill
```

### Persistent execution and recovery

Persistence is opt-in and may store prompts, task data and tool results in an
unencrypted local database. This mode supports the existing read-only tools.

```bash
devagent state run "Find the bug in calculator.py" \
  --workspace examples/calculator \
  --state-db "$HOME/.devagent/state.db" \
  --allow-sensitive --mcp --retrieval bm25 --token-budget 12000 \
  --skill bug-fixer

devagent state sessions --state-db "$HOME/.devagent/state.db"
devagent state runs SESSION_ID --state-db "$HOME/.devagent/state.db"
devagent state inspect RUN_ID --state-db "$HOME/.devagent/state.db"
devagent state answer RUN_ID --state-db "$HOME/.devagent/state.db"
devagent state resume RUN_ID --state-db "$HOME/.devagent/state.db" \
  --approval-file /path/to/approval.json --allow-sensitive
```

Recovery checks the checkpoint, execution history, configuration, workspace,
ownership and remaining model-round budget. Unknown external operation outcomes
require manual reconciliation. See the [persistent CLI guide](docs/cli-persistence.md).

## Autonomous Coding Agent

The coding agent accepts editable-file boundaries, obtains a model proposal,
validates and previews the patch, and requests human approval before applying
it or executing sandbox tests. Structured source proposals are the default;
`--proposal-format diff` selects the original unified-diff mode. A valid model
proposal or a successful process exit alone does not establish a verified fix.

Build the independently versioned local test image:

```bash
docker build --pull=false -t devagent-pytest:0.1.0 docker/pytest
```

Then run an interactive repair task:

```bash
devagent repair "Fix the incorrect addition function" \
  --workspace ./calculator --editable calculator.py --max-attempts 3
```

Repair tasks may send selected source and test feedback to the configured model
provider. See the [coding-agent architecture](docs/coding-agent-architecture.md)
and [benchmark methodology](docs/evaluation/coding-agent-benchmark.md).

## Multi-Agent Orchestration

`single` is the default repair strategy. The `multi` strategy runs planner,
coder, reviewer and tester roles sequentially, with a shared model-call limit:

```bash
devagent repair "Fix the addition bug" --workspace ./my-project \
  --editable calculator.py --strategy multi --max-attempts 3 \
  --max-model-calls 10 --json
```

Human approval and real test results remain authoritative. The separate
read-only parallel scheduler is not the coding workflow. A model-call limit
is not a fixed token or cost limit. See the
[multi-agent architecture](docs/multi-agent-architecture.md).

## Web Dashboard

The React dashboard displays task status and SSE events and provides explicit
approval and cancellation controls. To run the real coding runtime in one local
process, build the frontend and configure a dedicated workspace outside the
service source and dashboard build directories:

```bash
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
`read` prompt, then open `http://127.0.0.1:8000`. Runtime `/api/v1` requests
require the Bearer Token; the dashboard keeps it in runtime memory. Real tasks
also require explicit consent to send task text, selected source and bounded
test feedback to the configured provider. Writes and test execution still
require individual human approvals.

The service exposes disabled, simulated and explicitly enabled runtime modes.
Its in-memory tasks, approvals and event history do not survive a restart.
See the [service architecture](docs/service-architecture.md).

## Docker Deployment

Start the simulated dashboard and stop it when finished:

```bash
docker compose --env-file /dev/null -f compose.demo.yml up --build -d
docker compose --env-file /dev/null -f compose.demo.yml down
```

The demo listens on `http://127.0.0.1:8000`, uses a non-root container and a
read-only root filesystem, and does not call a model, modify real source or run
real tests. Its approvals demonstrate the workflow and require explicit input.
No Docker socket, real workspace or model credentials are mounted.

If Docker Hub is unreachable, the base images can be selected from the official
AWS Public ECR Docker Library copies:

```bash
docker compose --env-file /dev/null -f compose.demo.yml build \
  --build-arg NODE_BASE_IMAGE=public.ecr.aws/docker/library/node:22-bookworm-slim \
  --build-arg PYTHON_BASE_IMAGE=public.ecr.aws/docker/library/python:3.11-slim
docker compose --env-file /dev/null -f compose.demo.yml up -d --wait --wait-timeout 90
```

## Evaluation Results

### Service workflow evaluation

A local simulated ASGI evaluation ran 10 isolated trials for each of the approve,
deny and cancel scenarios. The summary and per-scenario results were:

| Metric | Result |
| --- | ---: |
| Mode | simulated ASGI |
| Total / passed / failed | 30 / 30 / 0 |
| Workflow success rate | 100% (30/30) |
| Task creation latency, mean / P50 / P95 | 1.072 / 1.046 / 1.343 ms |
| Workflow latency, mean / P50 / P95 | 3.788 / 3.436 / 5.253 ms |
| Source integrity | 30/30 |
| SSE replay correctness | 30/30 |

| Scenario | Passed | Mean workflow latency | P95 workflow latency |
| --- | ---: | ---: | ---: |
| Approve | 10/10 | 4.863 ms | 5.837 ms |
| Deny | 10/10 | 3.427 ms | 3.749 ms |
| Cancel | 10/10 | 3.074 ms | 3.302 ms |

These are local simulated ASGI measurements. They exclude real LLM inference,
network transfer, browser rendering and human waiting time. Source integrity
checks compare the synthetic `calculator.py` before and after each trial. A
simulated workflow success is not a verified code repair. Latency distributions
use successful samples only; P95 uses the nearest-rank method.

To reproduce the evaluation after building `web/dist`:

```bash
python scripts/eval_service.py --trials 10 --web-dist web/dist \
  --output-dir /tmp/devagent-service-evaluation
```

The output directory must not already exist. `results.csv` records individual
trials, including failures, and `summary.json` contains counts and latency
statistics. Creation latency measures the task POST; workflow latency runs from
that POST through terminal-state polling and excludes subsequent SSE checks.

### Earlier evaluations

- **Retrieval:** on a frozen six-query benchmark, hybrid retrieval achieved
  Hit@3 83.33% and MRR@3 0.5278; the Chinese query missed in all evaluated
  modes. See the [retrieval report](docs/evaluation/retrieval-baseline.md).
- **Coding repair:** the final structured-proposal run independently verified
  6/6 synthetic tasks. This small result does not establish performance on
  arbitrary repositories. See the [coding benchmark](docs/evaluation/coding-agent-benchmark.md).
- **Multi-agent:** both single- and multi-agent workflows have verified results
  for all six synthetic tasks across original and follow-up experiments. The
  original approval denial remains recorded; the results do not establish a
  multi-agent accuracy advantage. See the [comparison](docs/evaluation/multi-agent-benchmark.md).
- **Context:** an offline same-order MCP replay increased selected source-line
  coverage from 174/348 to 264/348. This is an evidence-selection measurement,
  not a model accuracy guarantee. See the [end-to-end report](docs/evaluation/agent-end-to-end.md).

## Security Model

- Workspace access, tool allowlists and structured arguments constrain agent
  operations. Only load trusted skills and connect to trusted MCP servers.
- Coding patches and sandbox tests require explicit human approval. Approval
  previews cannot be assumed to recognize every secret; keep credentials out
  of the workspace.
- The real service requires explicit runtime enablement, a Bearer Token and
  model-data consent. Origin and Host checks are browser-boundary protections,
  not a replacement for authentication.
- The demo binds to loopback and runs as non-root with a read-only root
  filesystem. The coding sandbox uses restricted containers; neither is a
  guarantee of complete isolation from a hostile local user or host.
- SQLite persistence is opt-in and unencrypted. Database fencing does not
  guarantee exactly-once external operations or stop external processes.

See the [service threat model](docs/service-architecture.md) and
[coding-agent security details](docs/coding-agent-architecture.md).

## Project Structure

```text
devagent/
├── .github/workflows/       # CI
├── docker/                  # demo service and test sandbox images
├── docs/                    # architecture and evaluation reports
├── examples/                # calculator and fictional career examples
├── scripts/                 # evaluations and smoke tests
├── skills/                  # built-in SKILL.md definitions
├── src/devagent/
│   ├── coding/              # repair, approvals and sandbox integration
│   ├── context/             # retrieval, budgets and finalization
│   ├── mcp/                 # MCP client, adapter and filesystem server
│   ├── memory/              # persistent state and checkpoints
│   ├── orchestration/       # multi-agent workflows
│   ├── providers/           # model provider interfaces
│   ├── runtime/             # agent loop and harness
│   ├── service/             # API, task management and events
│   ├── skills/              # discovery and routing
│   └── tools/               # tool execution
├── tests/
├── web/                     # React dashboard
├── compose.demo.yml
└── pyproject.toml
```

## Limitations

- The service is for trusted local single-user use, not production-grade
  multi-tenant isolation. In-memory service state is lost on restart.
- Real runtime calls cannot always be forcibly cancelled once started, and
  approved changes are not automatically rolled back.
- Persistent recovery supports specified read-only execution boundaries;
  uncertain external side effects are not automatically replayed, and session
  grouping does not automatically inject cross-task semantic memory.
- Coding repair is limited to authorized Python source and requires review;
  deterministic diffs and sandbox tests cannot establish universal correctness.
- Multi-agent coding workflows are sequential and do not have persistent
  recovery. Evaluation samples are small and are not general performance claims.
- Context budgets are estimates, and retrieved evidence may be incomplete or
  misinterpreted. The skill selector uses deterministic keyword matching.

## Testing

```bash
python -m pytest -q
python -m compileall -q src scripts tests
python -m pip check
cd web && npm test && npm run build && npm run lint
```

Docker integration tests can be enabled with
`DEVAGENT_DOCKER_INTEGRATION=1 python -m pytest -q` when Docker and the test
image are available. GitHub Actions runs Python tests on Ubuntu and macOS,
frontend checks and an isolated simulated Docker Demo smoke job without real
model credentials or interactive approvals.

## License

[MIT](LICENSE)
