# DevAgent Service Architecture

## 1. Overview

Phase 7 introduces a service and application layer for DevAgent.

The existing runtime remains responsible for model execution,
tool calling, context management, persistent state, coding repair,
and multi-agent orchestration.

The service layer exposes these capabilities through a controlled
API without duplicating runtime logic.

## 2. Design Goals

- expose agent capabilities through REST APIs
- support bounded background task execution
- stream structured execution events
- support human approval through service interfaces
- provide task status and execution metrics
- preserve existing CLI compatibility
- reuse existing runtime components
- provide a foundation for real-world agent applications

## 3. Architecture

The system consists of five layers:

1. web application
2. API service
3. task management and approval coordination
4. agent runtime
5. storage and external providers

The frontend communicates with the API service.

The API service validates requests and delegates execution
to a task manager.

The task manager invokes existing DevAgent runtime components.

The runtime continues to enforce its own execution limits,
tool policies, and workspace restrictions.

## 4. Proposed Package Structure

The initial service package will contain:

    src/devagent/service/
        __init__.py
        models.py
        config.py
        manager.py
        executor.py
        events.py
        approvals.py
        api.py

The frontend will be introduced in a later phase.

## 5. API Design

The proposed API is versioned under /api/v1.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /health | Service health |
| POST | /api/v1/tasks | Create a task |
| GET | /api/v1/tasks | List tasks |
| GET | /api/v1/tasks/{task_id} | Inspect a task |
| GET | /api/v1/tasks/{task_id}/events | Stream execution events |
| POST | /api/v1/tasks/{task_id}/cancel | Request cancellation |
| GET | /api/v1/tasks/{task_id}/approvals | List approval requests |
| POST | /api/v1/tasks/{task_id}/approvals/{approval_id} | Resolve approval |

These endpoints describe the target interface.
They do not imply that all capabilities are implemented in Phase 7.1.

## 6. Task Lifecycle

A service task may occupy one of the following states:

- pending
- running
- waiting_approval
- cancellation_requested
- completed
- failed
- cancelled
- interrupted

State transitions must be explicitly validated.

Completed, failed, cancelled, and interrupted tasks are terminal.

A cancellation request does not prove that an external operation
has stopped.

A task must not be marked cancelled until the execution outcome
supports that transition.

## 7. Execution Management

The initial service implementation uses a bounded task queue
and a configurable execution concurrency limit.

Blocking runtime and provider operations must not block
the API event loop.

Each execution receives an independent runtime context.

Provider invocation budgets remain enforced by the runtime.

The initial service supports a single service process.
Distributed task execution is outside the initial scope.

### Phase 7.3: in-memory background execution

The application factory keeps execution disabled unless an executor
is explicitly injected. Disabled mode creates pending records only.
The simulated executor is for local demonstrations and tests: it does
not call a model, access source files, run tests, or perform code repair.
Its completion is not a claim that a repair was verified. The health
response distinguishes disabled, simulated and explicitly enabled runtime
execution modes.

When enabled, a bounded in-memory queue feeds a fixed number of asyncio
workers. Each worker claims a pending task atomically and runs the
blocking executor in a thread, keeping the API event loop responsive.
The default limits are two concurrent executions and 32 queued tasks.
Submission coordinates queue capacity and record creation; full queues
or a full task registry result in HTTP 503 without an orphaned record.
An already-cancelled queued entry retains its queue slot until a worker
dequeues and skips it.

The supported transitions are `pending → running` or `pending →
cancelled`, `running → completed | failed | interrupted |
cancellation_requested`, and `cancellation_requested → cancelled |
completed | failed | interrupted`. Approval-capable execution additionally
uses `running → waiting_approval → running` and permits cancellation while
waiting. Terminal tasks are never restarted.

`POST /api/v1/tasks/{task_id}/cancel` cancels pending tasks immediately.
For running tasks, it records `cancellation_requested` before setting a
per-task cooperative cancellation signal. Repeated requests are
idempotent; cancelling a terminal task returns HTTP 409, and an unknown
task returns HTTP 404. A running task becomes cancelled only when the
executor confirms that outcome. If it completes normally in a race with
cancellation, the completed result is retained. An unexpected executor
exception is recorded as interrupted with a bounded diagnostic code,
not raw exception text.

Shutdown stops accepting new executions, cancels queued tasks, requests
cooperative cancellation of running tasks and waits for workers to
finish. Cancelling an asyncio coroutine does not prove that its underlying
thread has stopped. The simulated executor is bounded and cooperative;
future arbitrary blocking executors may not stop within a fixed time.
The registry and queue are process-local and are lost on restart; they do
not provide persistence, recovery, distributed scheduling or exactly-once
external side effects.

### Phase 7.6: explicitly enabled coding runtime

`create_runtime_app(workspace_root, *, enabled, service_token,
provider_factory)` opts into actual coding repair. When arguments are
omitted, the workspace comes from `DEVAGENT_WORKSPACE_ROOT`, enablement
requires `DEVAGENT_SERVICE_ENABLE_RUNTIME=1`, and the access token comes
from `DEVAGENT_SERVICE_TOKEN`. Startup fails if runtime is not explicitly
enabled or the token is missing or invalid. No project directory or home
directory is selected implicitly as a workspace. The provider is created
only when a model call is needed.

Every `/api/v1` request in runtime mode requires `Authorization: Bearer`
with the configured token. The token is not supported in a URL. The API
retains local trusted-host and same-origin restrictions, and does not add
permissive CORS. This is a trusted local, single-user boundary, not a
production multi-tenant authentication system. Each runtime task must
explicitly provide `allow_model_data: true`: the task, selected source and
bounded test feedback may be sent to the configured provider. Reference
providers used in offline tests do not demonstrate real model performance.

Runtime uses one worker and independent per-task providers, approval gates
and repair contexts. It revalidates workspace paths before execution and
uses existing approved actions and Docker test execution. Path validation
does not replace operating-system isolation or prevent other processes
from changing the workspace. Cancellation and action starts are serialized:
no new model or tool call starts once cancellation wins the boundary.
Already started calls cannot be forcibly stopped or automatically rolled
back. Their observed results are preserved where available; unknown side
effects are reported as interrupted. A blocked external provider may delay
shutdown.

Runtime summaries expose bounded test counts, repair status, approval
outcome and available usage without raw output, prompts or source. Unknown
usage remains null. `already_passing` is distinct from a verified repair;
only real test verification can set `repair_verified` to true.

## 8. Event Streaming

Phase 7.4 exposes committed task lifecycle updates at
`GET /api/v1/tasks/{task_id}/events` using Server-Sent Events (SSE).
Each task has its own positive, strictly increasing sequence beginning at
1. Task creation and each valid state transition commit their event under
the same registry lock as the task state; unsuccessful or duplicate
transitions do not create events. Each event contains only its task ID,
sequence, timestamp, status, type and bounded safe metadata. Task text,
source, prompts, workspace paths and raw exceptions are not included.

Frames use `text/event-stream`, with `id`, `event` and JSON `data` fields
followed by a blank line. Clients may reconnect with `Last-Event-ID` to
receive only later events. The endpoint rejects invalid or future cursors;
if the requested history has been evicted, or an initial request cannot
replay the complete history, it returns HTTP 409 before opening the stream.
If an active client falls behind the bounded history, a `stream_reset`
control frame ends the stream without inventing a lifecycle event ID;
the client should fetch the task snapshot again.

History reads are independent snapshots: subscribers do not consume one
another's events. Streams poll asynchronously with bounded frequency,
emit `: heartbeat` comments while idle, and close once a terminal task's
events have been sent. Heartbeats do not consume sequence numbers or
history. Connections are capped; excess requests receive HTTP 503.
Disconnecting releases the subscription but does not cancel the task.
The default history limit is 128 events per task, the default connection
limit is 16, and the default heartbeat interval is 10 seconds. A response
asks proxies not to buffer, but individual proxies may ignore that header.

Service lifecycle and approval events are available. Runtime model and
approved tool calls also record started/completed/failed events at their
actual execution boundaries; no event is invented for a call that did not
start. These events do not include source, prompts, credentials or test
output. They do not represent every internal runtime operation. Event
history is in memory and does not survive process restart or provide
durable delivery.

## 9. Human Approval

Write operations and sandboxed test execution continue to require
explicit human approval.

Approval requests must be associated with:

- task identity
- operation identity
- operation digest
- workspace identity
- expiration time

Approvals are single-use and operation-specific.

The API must not automatically approve operations.

An API approval decision must satisfy the existing runtime
approval requirements before the operation is executed.

Expired, duplicate, or mismatched approval decisions are rejected.

### Phase 7.5: local simulated approval

Trusted internal executors can request a bounded approval preview. The
registry atomically coordinates the task, approval and event history:
requesting approval moves a running task to `waiting_approval`; a worker
remains occupied until a decision, cancellation or deadline. A decision
is bound to the task, approval ID and operation digest. A pending ticket
can be approved, denied, expired or cancelled. An approved ticket can be
consumed once, or expire or be cancelled before consumption. Consumed
means the service delivered that decision once; it does not prove that a
write or test occurred.

Expiration is checked using a monotonic deadline, including between
approval and consumption. Cancelling or shutting down while approval is
pending invalidates any unconsumed decision and wakes the worker. The
service cannot undo an operation that has already occurred.

`GET /api/v1/tasks/{task_id}/approvals` lists approval records, and
`GET /api/v1/tasks/{task_id}/approvals/{approval_id}` returns the complete
bounded operation preview for review. `POST` to the latter endpoint
accepts a JSON decision and matching operation digest. Unknown IDs return
404; mismatched, repeated, expired, cancelled or consumed decisions return
409; invalid payloads return 422. Mutating requests with an untrusted
Origin are rejected. Approval creation is internal only.

The simulated executor requests separate synthetic `apply_patch` and
`run_tests` approvals, and neither edits files nor runs tests. Its
`completed` status is not a verified repair. `approval_requested`,
`approval_resolved`, `approval_consumed` and `task_resumed` SSE events
contain only safe identifiers and state, not the full preview. Preview
details are retrieved separately through the approval API.

`create_approval_demo_app()` explicitly enables this simulation; the
ordinary factory remains disabled unless an executor is injected.
Approval records and events are in memory and not recoverable after a
restart. Simulation does not authorize real runtime actions.

### Phase 7.6: runtime approval bridge

The runtime bridge presents the actual core test or patch approval, its
operation digest, and the complete bounded preview. Patch previews include
the relative path, preview digest and full unified diff; test previews
include the command, source digest and sandbox limits. The service consumes
its approval once before returning the decision to the existing repair
loop; the core `ApprovalGate` still independently checks and consumes its
own authorization, workspace identity, fingerprints and preview digest.

The patch preview filter rejects oversized or suspicious content instead
of truncating it. It is intentionally conservative and rejects many normal
patches containing strings or comments; it cannot recognize every possible
secret. Use only an authorized workspace kept free of credentials. This
local approval interface is not a substitute for production access control.

## 10. Security

The initial service is intended for trusted local use.

The default listening address will be loopback only.

Workspace access must be restricted to configured roots.

The service must not expose arbitrary host filesystem access,
arbitrary shell execution, or unrestricted model-controlled tools.

Credentials remain outside task payloads and execution events.

Externally exposed deployments require additional authentication,
authorization, transport security, and isolation controls.

### Phase 7.8: local dashboard deployment

The built dashboard and API can be served by one local process. Build the
frontend with Node.js 22 and npm 11.21.2 (`npm ci --include=optional`, then
`npm run build` in `web/`), install the Python `service` extra, and run
`python -m devagent.service.deployment --mode runtime` with an explicit
workspace root, runtime enablement and service token. The deployment process
binds to `127.0.0.1:8000`; its workspace must not overlap the built assets
or service code, including through resolved symlinks.

`create_demo_web_app()` enables only the existing simulated approval
executor. The supplied Compose demo can be started and stopped with:

```bash
docker compose --env-file /dev/null -f compose.demo.yml up --build -d
docker compose --env-file /dev/null -f compose.demo.yml down
```

When Docker Hub is unreachable, the `NODE_BASE_IMAGE` and
`PYTHON_BASE_IMAGE` build arguments can select the official AWS Public ECR
`docker/library/node:22-bookworm-slim` and `docker/library/python:3.11-slim`
images. See the README for the complete build command. The defaults remain
the Docker Hub images.

The demo container is non-root, has a read-only root filesystem, binds its
port to host loopback and has bounded resources. It has no host Docker
socket, real workspace mount or model credentials, and does not perform
real repair or test execution. It remains distinct from the opt-in runtime.

The deployment guard accepts only local Host and HTTP Origin values for
port 8000, limits request bodies to 64 KiB including streamed bodies, and
times out slow request bodies. It adds same-origin CSP and other response
headers without buffering SSE. Vite development keeps its separate local
proxy configuration. Origin checks protect the local browser boundary;
they are not authentication. Runtime `/api/v1` routes continue to require
the Bearer Token and `allow_model_data` consent. Neither local path checks
nor this token provide production multi-tenant or operating-system
isolation. Logs and responses must not expose token values, raw exceptions
or sensitive host paths. In-memory task, approval and event histories do
not survive service restart.

### Phase 7.9: simulated service evaluation

After installing the service extra and building `web/dist`, run
`python scripts/eval_service.py --trials 10 --web-dist web/dist --output-dir /tmp/devagent-service-evaluation`.
The output directory must be new. Each trial creates its own temporary
workspace and simulated service, then exercises approve, deny or cancel via
the ASGI API. It checks the source remains unchanged, the approval outcome,
terminal status, event order and `Last-Event-ID` replay. No model or real
coding runtime is used.

`results.csv` contains one row per scenario and trial, including failed rows
with a diagnostic type. Its columns are `scenario`, `passed`, `status`,
`create_ms`, `workflow_ms`, `approval_count`, `event_count`,
`source_unchanged`, `sse_replay_verified`, `diagnostic` and `trial`; unknown
values are empty. `summary.json` contains `mode`, `total_runs`, `passed_runs`,
`failed_runs`, `workflow_success_rate`, `latency_sample_count`,
`create_latency_ms`, `workflow_latency_ms`, `source_unchanged_runs`,
`sse_replay_verified_runs`, `scenario_results` and `trials_per_scenario`.
Each latency distribution contains `mean`, `p50` and `p95`, with `null`
values when no successful samples are available.
Only successful samples contribute to latency statistics; P95 is calculated
by nearest rank. Create latency spans the task POST until its response;
workflow latency spans that POST through terminal-state polling and excludes
subsequent SSE verification. These in-process ASGI measurements are not
internet latency, browser rendering or model repair performance.
A simulated workflow success is not evidence of a verified code repair.

## 11. Persistence

Existing persistent runtime components should be reused where
their execution contracts are compatible.

Service task state and runtime execution state are separate concepts.

A valid service task record does not automatically imply that
the underlying agent execution is safely resumable.

Uncertain external side effects must not be retried automatically.

Initial in-memory service components must be documented as
non-durable.

## 12. Testing Strategy

The service layer will be validated through:

- request and response model tests
- API contract tests
- task lifecycle tests
- concurrency limit tests
- approval lifecycle tests
- event streaming tests
- cancellation and timeout tests
- workspace isolation tests
- existing runtime regression tests
- Docker integration tests

Ordinary CI must not require real model API credentials.

## 13. Scope

Phase 7 introduces the service and application layer.

It does not replace existing runtime implementations.

Distributed scheduling, automatic recovery of uncertain operations,
multi-tenant isolation, and arbitrary browser automation
are outside the initial implementation scope.

These capabilities require separate design and validation.
