# Phase 4.1: Memory and Execution State Architecture

Status: Phase 4.1 design, with the standalone Phase 4.2 domain models and
local state transitions, the Phase 4.3 SQLite storage foundation, the
standalone Phase 4.4 execution event log and Phase 4.5 checkpoint management
implemented. The store is opt-in and is not integrated into the agent loop;
default execution remains ephemeral. Session-memory retrieval, real recovery
and the proposed CLI remain future work. Normal execution completion is not a
judgment that the answer is correct.

Phase 4.2 uses Pydantic v2, already a project dependency. `memory.models`
defines the single `RunStatus` enum and validated UUID, UTC, counters and
versioned JSON models. `runtime.state` applies the table in section 5 to a
new local `Run`, increasing its in-memory version and updating its timestamp.
The recovery authorization holds caller-supplied, run-and-version-bound
attestation references; it does not verify liveness, tool quiescence, ownership,
workspace identity or checkpoint integrity. Nested JSON values are defensively
copied on construction, but the Pydantic frozen setting is shallow: callers
must not treat a model as a durable immutable checkpoint. Schema validation is
not sensitive-data classification. The standalone `Checkpoint` is a data
container; Phase 4.5 adds checksummed snapshot validation, while external
recovery safety and full recovery protocol validation remain future work. The local version is not database CAS
or fencing. Existing Runtime/CLI flows do not create or use these models.
`attempted_model_rounds` counts invocation attempts at the logical-round
boundary; `completed_model_rounds` counts responses received, including a
response later rejected by the provider. These correspond to the existing
`steps` and response-received `RoundMetrics` boundaries, respectively. A
`committed_tool_results` count denotes recorded tool outcomes, including an
error result, and is not automatically populated from today's `tool_history`.
No counter implies that missing API usage was zero.

### Phase 4.3 implemented storage foundation

`memory.store.ExecutionStore` defines typed Session/Run creation, lookup,
listing and update, initial ownership acquisition, a shared transaction and
explicit close. `memory.sqlite_store.SQLiteStore` implements this protocol
using one connection per instance, restricted to the creating thread. A caller
must supply a path explicitly; importing the module creates no database.

The actual version-1 tables are deliberately smaller than the proposed full
event-sourcing design below:

| Table | Stored columns and constraints |
|---|---|
| `sessions` | UUID `session_id` primary key, nonnegative `version`, validated model JSON `data`. |
| `runs` | UUID `run_id` primary key; `session_id` foreign key; `status`, `version`, `owner_id`, `owner_epoch`, `max_steps`, `attempted`, `completed` and model JSON `data`. Status and counter ranges are checked. |
| `execution_events` | UUID `event_id` primary key, `run_id` foreign key, positive `seq` and JSON `data`; `(run_id, seq)` is unique. Phase 4.4 adds a controlled event API and transactional sequence allocation without changing this table. |
| `checkpoints` | UUID `checkpoint_id` primary key, `run_id` foreign key, positive `through_seq` and JSON `data`; `(run_id, through_seq)` is unique. Phase 4.5 adds a checkpoint manager without changing the table. |

UUIDs and UTC timestamps in model JSON use the existing canonical model
serialization. Indexed columns must agree with their JSON projection, both in
SQL checks and, for Session/Run, on validated reads. JSON is the complete model
representation; duplicated columns are constrained query/CAS projections.
Indexes cover runs by session and status, and events/checkpoints by run and
sequence. No public delete operation is provided.

Every connection enables foreign keys, a bounded busy timeout and `FULL`
synchronous mode. File databases use WAL after validating schema compatibility;
`:memory:` does not require WAL. Newly created parent directories and database
files use restrictive creation modes, subject to platform/umask semantics;
existing paths are not silently chmodded. The caller is responsible for a
private location, including database sidecars and backups. WAL assumes a local
filesystem; the store does not establish distributed coordination.

`PRAGMA user_version` is the database schema version, independent of the
model/checkpoint payload schema version. An empty version-0 database is
initialized transactionally at version 1. Nonempty unrecognized, altered,
detectably corrupt or future-version databases are rejected; initialization
never drops or replaces data. This is not a full database integrity scan.
There are no invented historical migrations. A schema change will require a
separately implemented transactional migration.

Transactions use `BEGIN IMMEDIATE`; CRUD operations join an enclosing store
transaction instead of committing it. Any failed write marks an outer
transaction rollback-only, including when the caller catches the write error.
Uncaught exceptions and interruptions roll back, and nested explicit
transactions are rejected. A store transaction must not span external API,
MCP, tool or user interactions. Lock contention has a bounded timeout and
raises a distinct `LockConflict`.

Run updates use a SQL version/owner/epoch predicate and check the lease, with
the previous database record validated before applying the state machine. A
state-machine result already has `version = old + 1`; the store writes that
value once, without incrementing it again. Original task, workspace, execution
policy, owner and epoch cannot be replaced by ordinary updates; counters
cannot decrease, and terminal states cannot be reopened. Initial acquisition
only applies to an unowned, initial `PENDING` run and sets epoch 1. No takeover,
ownership transfer or lease renewal is implemented; expiration blocks writes
and does not establish that an old worker or external operation stopped. Local
recovery attestations are structural only, not liveness verification.

Storage errors have separate missing-record, duplicate, version, ownership,
integrity, corruption, lock and schema-version categories and avoid including
record content. The store does not load environment variables or credentials,
but accepted free text may contain private information or secrets. It does not
classify or redact such content, obtain consent, encrypt SQLite files, provide
secure deletion, or safely persist arbitrary private data by itself; callers
must apply the privacy policy before use. `.gitignore` covers common SQLite
database and sidecar suffixes and `.devagent/state/`, not arbitrary paths.

### Phase 4.4 implemented event log

`ExecutionStore` now exposes `create_run_with_event`, `append_event`,
`transition_run_with_event`, `get_event`, `list_events` and `latest_event`.
The first creates a `PENDING` Run and its `RUN_CREATED` event together;
the transition operation commits a validated Run state and its corresponding
event together. The previous `create_run` and `update_run` methods remain
low-level compatibility APIs and do **not** promise event consistency. Future
runtime integration must use the event-aware business path. An event-aware
operation refuses a Run lacking its initial creation event.
It also checks that the current Run status agrees with the latest status event;
a low-level status update that omitted its event cannot be continued through
the event-aware path as though the history were complete.

The caller supplies an `ExecutionEvent` with its UUID; its required `seq` is
only a draft value. The store allocates the actual positive, per-Run sequence
and returns a new event. Allocation uses `MAX(seq) + 1` inside the same
`BEGIN IMMEDIATE` write transaction as insertion. The existing unique
`(run_id, seq)` and event-ID constraints remain in force; repeated event IDs
are rejected, including identical replays. A failed transaction leaves neither
a partial event nor a consumed sequence. Reads validate the model and its SQL
projections. `list_events` sorts ascending and uses an exclusive sequence cursor,
with a default page of 100 and a maximum of 1000; a missing Run raises an error,
while an existing empty history returns an empty page or no latest event.

Ordinary event append is limited to model start/finish/failure while the Run is
`RUNNING`. Tool start accompanies `RUNNING -> WAITING_TOOL`; tool finish or
failure accompanies `WAITING_TOOL -> RUNNING`. Run start, completion, failure,
interruption and resumption accompany their matching state transitions.
Calls are correlated by operation UUID, round and, for tools, provider
`tool_call_id`: a terminal call event requires one matching unfinished start;
the same invocation cannot be started twice or finished and failed. A normal
Run completion is rejected while calls remain unfinished. Failure or
interruption leaves unknown call outcomes unknown. Recovery authorization is
still only the existing structural guard, not real recovery verification.
The current lifecycle check does not establish that a tool call was actually
emitted by a preceding model response, nor does it verify external side effects.
`CHECKPOINT_CREATED` is emitted only by the checkpoint manager; ordinary event
append cannot forge it.

Every protected event uses the owning Run's owner UUID, fencing epoch and
unexpired lease under the write transaction; they are checked again before the
outermost transaction commits. These checks cannot stop an
already-running external operation; lease expiry never transfers ownership.
Events are append-only through the public business API, not a tamper-proof
audit log: an external SQLite client can alter the file. There is no hash chain
or claim of exactly-once tool execution.

Ordinary model/tool payloads are restricted to typed metadata such as model or
tool identifier, round, safe relative path, result byte count, outcome,
estimated input and complete actual usage when available. Unknown usage stays
null or absent. Unknown payload keys, raw prompts, tool arguments, full results
and exception text are rejected. Identifier and path filters reduce accidental
disclosure, but are not a complete secret or personal-data detector; callers
must not put sensitive content in metadata. No raw history is needed by the
event API, and errors avoid echoing rejected payloads.

### Phase 4.5 implemented checkpoint manager

The existing `Checkpoint` model now carries a versioned snapshot: original
system/user messages, uncompressed raw history, initial and active retrieval
evidence, committed model responses and tool results, pending calls, in-flight
operation IDs, per-round metrics and usage, Run status/version and counters,
and configuration/workspace fingerprints. The Provider's original
`tool_call_id` is unchanged; the internal operation mapping uses
`<round>:<tool_call_id>` so IDs may recur in different rounds. Pending tools
are not yet started; an in-flight tool is recorded separately as an unknown
outcome, not as a safely replayable pending request. Legacy, incomplete model
objects remain readable as domain data but cannot be sealed as valid snapshots.

`memory.checkpoint` validates `before_model`, `model_in_flight`,
`model_response_committed`, `tools_pending`, `tool_in_flight`,
`tool_results_committed` and `final_answer` cursors. It checks original
system/user messages, structured assistant calls and paired tool messages,
ordered pending calls, operation IDs, round counters and usage. It does not
mistake compressed or finalization messages for a complete history merely
because they are valid JSON. Some prior failures that received a provider
response but have no preservable response message cannot yet be represented as
a complete snapshot and are rejected.

Snapshot JSON uses UTF-8 and sorted keys with stable separators; array order
is retained and NaN/infinity and runtime objects are rejected. SHA-256 covers
the complete canonical snapshot except the checksum field itself, including
checkpoint/Run IDs, `through_seq`, version, status and cursor. The stored
JSON including checksum is capped at 2 MiB by default; independent seal/verify
functions accept a limit. A lightweight size/cycle precheck runs before the
Store copies a draft; the Store also rejects oversized persisted records before
returning their content. Data is never silently truncated. A checksum detects
accidental corruption; it is not authentication, encryption or tamper proof.

`configuration_fingerprint` hashes a fixed non-secret manifest containing
provider/model, retrieval mode, skill identifier and optional content digest,
workspace identifier, model-step and token budgets, and optional system-prompt,
tool-schema and embedding identifiers/digests. The Store compares known fields
with the Run; absent optional digests and workspace-content fingerprints remain
unverified. This does not scan the workspace or verify a live provider/tool.

`save_checkpoint`, `get_checkpoint`, `list_checkpoints` and
`latest_checkpoint` are exposed through `ExecutionStore`. Save requires
explicit `allow_sensitive=True` and matching Run version, owner, epoch, lease,
status, configuration and event history. It can join a surrounding transaction
and atomically update a Run, write its associated call/state event, write a
`CHECKPOINT_CREATED` event and insert the sealed checkpoint. The checkpoint's
`through_seq` and checkpoint sequence are the creation event's per-Run
sequence: strictly increasing but not necessarily contiguous. The event contains
only the checkpoint UUID; snapshot checksum does not appear in that event, so
no circular hash is needed. Existing database schema version 1 is unchanged.
Completed, failed or interrupted state may be snapshotted as part of its
authorized state transition. An already terminal Run cannot accept an
independent new checkpoint; interrupted or failed snapshots may still record
an operation whose external outcome is unknown.

Reads verify checksum, projections, creation-event linkage and the call/event
history *as of* `through_seq`; later events cannot retroactively complete an
earlier in-flight snapshot. The latest persisted checkpoint is verified and
corruption raises an error without falling back to an older one. Even a valid
latest checkpoint can be stale or unsafe to resume. The event log contains
metadata only, so matching IDs and outcomes cannot independently prove that
saved model/tool content equals the original external response.

Checkpoint data can contain private tasks, source and tool results. Known
credential patterns and fields are rejected and object representations omit
private fields, but automated checks cannot identify every secret. The caller
must review data and explicitly authorize storage. SQLite does not encrypt
content, and checksum verification does not establish a stopped process,
workspace identity, current tool state, permission to repeat an operation or
safe recovery. Real resume and external side-effect reconciliation remain out
of scope.

The remaining sections describe the broader target design, not all features
already implemented by this standalone store.

## 1. Motivation

A process crash currently loses the state needed to continue a run. We need a
local, inspectable recovery record and selectively reusable session memory,
without placing a database inside the agent loop or relaxing the existing
workspace, tool and context protections. The design prioritizes safe stopping
when an external action is uncertain over availability or automatic retries.
It does not claim exactly-once external model or tool execution.

## 2. Existing Runtime Analysis

- `Agent.run()` (`src/devagent/runtime/loop.py`) resets its per-task state,
  creates system/user messages, obtains tool schemas and optionally prepares
  retrieved evidence. Its local `messages` list is the raw execution history;
  it is not exposed by `ExecutionResult` and disappears when the call returns.
- Each round constructs step guidance and a separate model request. With a
  context engine `fit_round()` compresses eligible tool results and evicts
  retrieved evidence on a request copy, leaving raw history intact. Baseline
  skips ordinary-round budget enforcement. The final round builds an
  independent system/user-only finalization request from raw successful tool
  results and initial evidence; it sends no tool schema.
- `steps` increments just before `provider.complete()`. The response and
  optional `last_usage` are handled after the call returns; the normalized
  assistant message is appended to raw history. A valid answer returns early;
  empty or DSML protocol text is rejected. The final round never executes
  structured tool calls and exhaustion raises `MaxStepsExceeded`.
- Tool calls within a response are executed sequentially; each result is
  appended with its original `tool_call_id`. The synchronous `execute()`
  boundary and the model provider are external to any transaction. The
  DeepSeek client currently permits an internal retry, so one logical model
  round need not equal one HTTP attempt or one billable request.
- The harness returns `ExecutionResult` with answer, attempted steps, tool
  names, `ContextInfo`, `RoundMetrics` and sanitized `ToolDiagnostic`s.
  `ExecutionFailure` wraps a caught `Exception` and a partial snapshot; a
  forced process death cannot produce that snapshot. `RoundMetrics` separates
  estimated context savings from actual `TokenUsage`, which may be unavailable.
  DeepSeek `last_usage` is process memory, not a durable usage ledger.
- MCP uses a live stdio server and AnyIO worker; a new process must reconnect
  and rediscover allowed tools. File restrictions are application-level and
  cannot sandbox an arbitrary MCP server. After process exit, raw history,
  selected retrieval evidence, model/tool in-flight state, counters, metrics,
  diagnostics and MCP connections are lost unless separately recorded by the
  caller. Existing CLI stdout/stderr is not a recovery checkpoint.

## 3. System Architecture

```mermaid
flowchart LR
    U[User / CLI] --> H[Harness]
    H --> A[Agent loop]
    A --> CE[Context Engine and finalization]
    A --> P[Model Provider]
    A --> T[Local / MCP tools]
    H -. opt-in .-> S[Execution Store interface]
    A -. durable boundary operations .-> S
    S --> DB[(SQLite)]
    S --> MM[Session memory records]
    MM --> SEL[Budgeted memory selection]
    SEL --> CE
    H --> REC[Recovery coordinator]
    REC --> S
    REC --> A
```

The runtime depends on a small `ExecutionStore` protocol, not `sqlite3`.
Proposed operations: create/read session and run; acquire/renew/release owner;
commit a version-checked transition with ordered events and an optional
checkpoint; load/verify the latest checkpoint and subsequent events; query
redacted diagnostics; manage memory; delete a session. A SQLite adapter owns
transactions. An ephemeral no-store path remains the default: no database,
state initialization, session allocation, migration or behavior change.
Storage errors on an opted-in run fail closed before the next external call;
they never silently downgrade to ephemeral mode.

## 4. Domain Models

All entity IDs are independently generated UUIDs, serialized as canonical
lowercase strings. All timestamps are UTC RFC 3339 with `Z` and fixed
microsecond precision. Ordering uses event sequence, not wall-clock time.
JSON is UTF-8 standard JSON: strings, booleans, null, arrays and objects with
finite numbers; canonical encoding (sorted keys, fixed separators, no NaN)
is used for fingerprints and checksums. Per-record `schema_version` describes
the payload independently of the database schema version. Reject unknown
future payload versions instead of guessing.

| Model | Required fields and meaning |
|---|---|
| `Session` | `session_id`, created/updated UTC, schema version, explicit retention/privacy settings, optimistic `version`, approved memory collection. Session groups related runs; it is not a conversation silently sent to the model. |
| `Run` | `run_id`, `session_id`, created/updated UTC, status, original task, non-secret workspace identity/config snapshot, provider/model identity and skill, tool/schema identities, retrieval settings, `max_steps`, token budget and output reservation, attempted/completed rounds, current execution cursor, owner/lease/fence, optional final answer or failure metadata. The task, answer and workspace identity are private. |
| `RunStatus` | `PENDING`, `RUNNING`, `WAITING_TOOL`, `COMPLETED`, `FAILED`, `INTERRUPTED`; `COMPLETED` and `FAILED` are terminal. Task quality is a separate unknown/pass/fail assessment, never inferred from status. |
| `ExecutionEvent` | `event_id`, `run_id`, per-run monotonic `seq`, UTC, event schema version, type, correlation/operation UUID, optional round and original `tool_call_id`, internal payload or reference, safe diagnostic projection. |
| `EventType` | `RUN_CREATED`, `RUN_STARTED`, `MODEL_STARTED`, `MODEL_FINISHED`, `MODEL_FAILED`, `TOOL_STARTED`, `TOOL_FINISHED`, `TOOL_FAILED`, `CHECKPOINT_CREATED`, `RUN_INTERRUPTED`, `RUN_RESUMED`, `RUN_COMPLETED`, `RUN_FAILED`. Event schemas specify which fields may be stored or displayed. Session-only memory changes use a content-free audit entry in the session, not a run event without a run. |
| `Checkpoint` | `checkpoint_id`, `run_id`, UTC, schema version, `through_seq`, canonical snapshot bytes/JSON, checksum algorithm and digest. Snapshot contains original system/task, complete recoverable raw messages and tool-call/result pairing, selected initial evidence, phase/cursor, pending calls and per-call outcomes, round counters/metrics, known usage, configuration fingerprint and any state needed to reconstruct finalization. |

A run has one immutable original task and execution policy. A model round has
a unique `(run_id, round_number)` and each execution attempt has its own
operation UUID. Each original tool call is identified by
`(run_id, round_number, tool_call_id)` and its ordered position, not by tool
name or arguments. Store original provider call IDs unchanged. Duplicate or
missing call IDs within a response prevent safe continuation. No model request,
tool arguments, content or configuration may serialize API keys, environment
variables or secrets from environment variables. The privacy policy below
constrains which content can be saved at all.

## 5. State Machine

```mermaid
stateDiagram-v2
    [*] --> PENDING
    PENDING --> RUNNING: acquire owner / start
    PENDING --> FAILED: validation failure
    PENDING --> INTERRUPTED: cancel before start
    RUNNING --> WAITING_TOOL: durable tool intent
    WAITING_TOOL --> RUNNING: durable result
    RUNNING --> COMPLETED: valid final answer committed
    RUNNING --> FAILED: unrecoverable error committed
    WAITING_TOOL --> FAILED: unrecoverable error committed
    RUNNING --> INTERRUPTED: quiesced or death proven
    WAITING_TOOL --> INTERRUPTED: quiesced or death proven
    INTERRUPTED --> RUNNING: validated recovery and ownership
    INTERRUPTED --> FAILED: recovery abandoned
```

A batch of tool calls remains `WAITING_TOOL` while a call is in flight; the
cursor records each call independently. Between calls it may transition back
to `RUNNING`, then persist the next intent and return to `WAITING_TOOL`.
`INTERRUPTED` is recoverable, including a reason such as manual resolution
required. `COMPLETED` and `FAILED` cannot resume or transition; a new explicitly
authorized run is needed and is not represented as recovery of the failed run.
A linked successor continuing the same work retains its predecessor's consumed
rounds and unknown cost; it cannot silently reset the original budget. An
exception with a safely recorded, potentially recoverable boundary
becomes `INTERRUPTED`; deterministic unrecoverable validation or budget failure
becomes `FAILED`. Never mark completion before answer validation and durable
commit. Cooperative cancellation stops new work and waits for a boundary.

A killed process may leave `RUNNING` or `WAITING_TOOL` behind. An expired
lease is **only suspected stale**, not proof of death: clock changes, long
requests, pauses and partitions can make a live worker appear stale. Display
that distinction and do not change status or restart work from expiry alone.
Automatic takeover additionally requires reliable local process-liveness proof
from a supervising owner/OS facility, guarding PID reuse with a process-start
identity, and a check that the old executor and outstanding external operation
have stopped or have a documented downstream fence. If proof is unavailable,
leave the run unresolved and require operator investigation; an approval alone
cannot make a still-running write safe. A database fencing token prevents a
stale owner from committing, but cannot fence an arbitrary MCP server or HTTP
request. Once quiescence is proven, compare-and-swap the old owner/fence to
record `RUN_INTERRUPTED`, then acquire a new fence for recovery.

## 6. SQLite Schema

One local database per user/state location, outside the indexed workspace by
default. Use Python `sqlite3`, UUID `TEXT` primary keys, `TEXT` canonical JSON
and UTC timestamps, `INTEGER` counters and generation numbers. Logical schema
below is the implementation contract, not executable migration code.

```mermaid
erDiagram
    SESSIONS ||--o{ RUNS : contains
    RUNS ||--o{ EXECUTION_EVENTS : records
    RUNS ||--o{ CHECKPOINTS : snapshots
    SESSIONS {
        text session_id PK
        integer schema_version
        integer version
        text created_at_utc
        text updated_at_utc
        text memory_json
    }
    RUNS {
        text run_id PK
        text session_id FK
        text status
        integer version
        integer owner_epoch
        text lease_until_utc
        text state_json
    }
    EXECUTION_EVENTS {
        text event_id PK
        text run_id FK
        integer seq
        text event_type
        text payload_json
    }
    CHECKPOINTS {
        text checkpoint_id PK
        text run_id FK
        integer through_seq
        text snapshot_json
        text checksum
    }
```

- `sessions`: ID, schema version, timestamps, `version`, policy and
  `memory_json` (versioned memory entries). `runs`: ID, session FK, status,
  schema version, timestamps, optimistic version, owner UUID, owner process
  identity, lease deadline, monotonic owner epoch, next sequence, and versioned
  run-state JSON with task/config/counters/result. Null owner/lease when not
  owned. Every JSON field is validated by the adapter against its payload
  version, size limits and data policy.
- `execution_events`: event ID, run FK, positive sequence, timestamp, event
  type, event schema version, operation UUID, nullable round/tool-call ID and
  internal payload JSON. `UNIQUE(run_id, seq)` and unique event ID preserve
  ordering and idempotent commit; a logical operation's result has an additional
  uniqueness key `(run_id, event_type, operation_id)`. A model/tool operation
  can have both a start and a finish type. Unique partial indexes also enforce
  one terminal outcome across finish/fail types per operation and one durable
  model outcome per `(run_id, round_number)`. The sequence is assigned inside the
  writer transaction, not from timestamps. Failed commit retries reuse event
  IDs; inconsistent duplicate payloads fail closed.
- `checkpoints`: ID, run FK, `through_seq`, created UTC, schema version,
  snapshot JSON, SHA-256 digest of canonical snapshot and its identity/version/
  sequence envelope. `UNIQUE(run_id, through_seq)`. It references a committed
  event sequence, including `CHECKPOINT_CREATED`; its snapshot describes the
  state after that event. Verify the envelope, digest, referential consistency,
  version and invariants before any recovery or external call. A checksum
  detects accidental corruption, not malicious modification.
- Foreign keys enabled on **every** connection; `NOT NULL`, enum `CHECK`,
  nonnegative counters, valid round limits and appropriate unique constraints.
  Index `runs(session_id, created_at_utc)`, `runs(status, lease_until_utc)`,
  `execution_events(run_id, seq)` and `checkpoints(run_id, through_seq)`.
  Cascading session deletion removes runs, events and checkpoints atomically;
  in-flight runs must first be safely quiesced. Memory is contained in the
  session row, not duplicated in a separate ungoverned store.

Set `PRAGMA journal_mode=WAL`, `foreign_keys=ON`, a bounded busy timeout and
`PRAGMA synchronous=FULL` for durable commits; verify settings rather than
assuming success. WAL has one writer and concurrent readers, not distributed
coordination; use a supported local filesystem, not shared/network storage.
Never hold a write transaction across a model, tool, user-confirmation or
filesystem operation. Database, `-wal`, `-shm`, backups and temporary files
inherit restrictive permissions. I/O errors, lock timeout, full disk and
corruption stop the persistent run safely; they must not erase old records.

Use `PRAGMA user_version` for database schema migrations and per-payload
versions for JSON. Open an exclusive maintenance window with no active runs,
back up safely, run numbered transactional migrations, update `user_version`
only on success, and reject newer unsupported schemas. Test rollback/reopen;
never silently discard data or auto-migrate while another worker runs.

## 7. Transaction Boundaries

Use short `BEGIN IMMEDIATE` write transactions. Every mutating operation checks
`run_id`, expected `version`, owner UUID, owner epoch and applicable status;
affected-row count must be exactly one. `owner_epoch` increases on each
acquisition. Heartbeats renew the lease using the same CAS; on any failed
renewal the worker stops starting actions and cannot commit their results.
Expiry alone is not authorization to acquire ownership as described above.

1. Atomically create a run, its `RUN_CREATED` event and initial checkpoint.
2. Before each provider request, atomically increment attempted rounds,
   persist the exact allowed request boundary/phase and `MODEL_STARTED`, and
   checkpoint. Only after commit may the request be made. Attempted rounds
   never decrease, including a request whose outcome is unknown.
3. After a response, atomically persist the normalized assistant message,
   correlated round/usage and `MODEL_FINISHED`, completed-round count, pending
   tool-call order or validated final answer, and checkpoint. A unique logical
   round outcome prevents double-counted usage. Unknown usage remains null;
   a failed/unknown response may still have incurred unmeasured API cost.
4. Before each tool call, atomically save its exact recoverable intent,
   `TOOL_STARTED`, cursor and `WAITING_TOOL` with a checkpoint. Execute only
   after commit. On return, atomically store its result, matching call ID,
   diagnostic projection and `TOOL_FINISHED`/`TOOL_FAILED`, update the cursor,
   state and checkpoint. Already persisted results are replayed into history,
   not re-executed; remaining calls retain original order and pairing.
5. Atomically commit validated final answer, `RUN_COMPLETED`, status and final
   checkpoint. Similarly, atomically persist partial metrics and failure or
   interruption event/status/checkpoint. A crash before commit exposes none of
   that transaction; after commit all of it is visible. The store must expose
   only committed state to readers.

No database transaction can include external API billing or tool side effects.
The protocol intentionally makes an unresolved action visible rather than
claiming an atomic commit across SQLite and an external system.
Tool capabilities must be declared explicitly; unknown tools are treated as
potentially side-effecting, including general Local or MCP tools. A returned
tool error does not prove that no side effect occurred.

## 8. Event Logging

Events are append-only while a run exists; ordering is the committed per-run
sequence, and event/operation IDs make retried writes idempotent. Event schema
must distinguish started, returned, failed and unknown, not infer success from
absence of an error. `MODEL_FINISHED` includes usage only when received and
valid; aggregate each persisted round outcome once. Keep actual provider usage,
estimated input and history/evidence/finalization savings separate.

Internal event and checkpoint payloads are private recovery material, not
ordinary logs. The default user-visible history is an allowlisted projection:
IDs, times, status, round number, tool name, safe relative path/range when
permitted, result status and byte count, usage availability and sanitized error
category. It never prints full task text, model requests, arbitrary tool
arguments, source content, user documents or raw exception strings. Projection
and export must not accidentally expose internal JSON. Sensitive content may
still exist in the private store if explicitly permitted under section 12.

## 9. Checkpoint Protocol

A checkpoint is an immutable self-contained snapshot at a committed event
sequence. The writer validates raw message order, original task, model/tool
message pairing and unique IDs, counters, pending operation cursor, evidence,
usage and policy before canonical serialization and hashing. It commits the
checkpoint, the `CHECKPOINT_CREATED` event and associated run update together.
A reader selects the newest committed checkpoint and checks its hash and
schema; if invalid, it stops and reports corruption, rather than falling back
silently to an older state that could cause duplicate actions. Any subsequent
committed events are applied in sequence with duplicate and gap checks.

Persist the initial selected evidence and exact recoverable tool results if
policy permits; rebuilding retrieval from a changed workspace can change both
citations and finalization. Reconstruct ordinary model context through the
existing budget/compression logic and finalization from validated raw evidence,
not from a persisted compacted request as if it were raw history. Record code,
prompt/skill, tool schema, workspace canonical identity and relevant source
content fingerprints plus model/retrieval/budget settings. Verify them before
resume. Unknown identity, drift or unavailable data stops automatic resume;
show a safe explanation and require a new run or an explicit, audited decision
under a separately designed reconciliation procedure. Hashing only previously
read files cannot prove the rest of a workspace has not changed.

## 10. Recovery Decision Table

Recovery first validates ownership/quiescence, schema/checksum, privacy policy,
workspace/config and remaining original round budget. Default behavior for an
unknown outcome is stop; no external operation is blindly retried.

| Crash boundary | Durable evidence | Recovery decision |
|---|---|---|
| Before model request intent | Last checkpoint says no request started | Start the next round only after durable intent and budget check. |
| Model request in progress, or response received but not committed | `MODEL_STARTED`, no durable outcome | Outcome and billing unknown; attempted round remains consumed. Do not fabricate usage or reuse its number. If prior request is quiescent, policy permits and budget remains, an explicit retry is a **new** logical round; otherwise stop. Provider internal retries can make exact billed HTTP attempts unknowable. |
| Model response committed, before tool start | Assistant message and pending calls durable; no `TOOL_STARTED` for next call | Resume at next unstarted call, after policy and config validation. Do not call the model again. |
| Tool executing | `TOOL_STARTED`, no durable result | Outcome unknown. Confirm old executor is stopped; do not re-run automatically. Non-idempotent/write tool requires safe stop and human reconciliation; use a documented downstream idempotency/fencing mechanism only when actually supported. |
| Tool executed, result not committed | Same as preceding row | Indistinguishable from in-flight or never completed. Never assume failure or repeat; reconcile manually, including side effects and result evidence. |
| Tool result committed | Matched durable call ID and outcome | Reconstruct result and continue at the next unstarted call or next model round; never re-execute completed calls. Verify all pairings before sending another model request. |
| Final answer generated but not committed | Model started, no committed validated final outcome | Treat as unknown model outcome; answer was not durably accepted. Same policy and budget as an unknown model request; do not claim completion. |
| Final answer and completion transaction committed | `RUN_COMPLETED`, answer and checkpoint | Return/display committed answer without another model call or metric increment. |

If the model response was committed but final status was not, the protocol
requires them in the same transaction for a valid final answer; an impossible
partial combination is an integrity error, not an excuse to infer completion.
For multi-call responses, recovery uses each call's durable cursor independently.
A human decision is recorded as an event, but does not remove the need to
establish executor quiescence and verify the workspace.

## 11. Session Memory

- **Raw Execution History** is the ordered original run messages and tool
  results. It supports pairing and finalization; it is not automatically shared
  across tasks.
- **Persistent Execution State** is the private durable events/checkpoints,
  configuration and cursors needed to resume one run.
- **Session-level Memory** consists of explicitly selected, user-approved,
  scoped facts or preferences across runs, with UUID, provenance, creation/
  update UTC, content, sensitivity, version and optional expiry. Do not infer
  a personal fact or promote model output without a user-approved source.
- **Model Context** is a temporary budgeted request assembled from the current
  task, trusted system rules, selected untrusted evidence and, if enabled,
  relevant approved memory. It is never the entire session history by default.

Memory creation/promotion is opt-in and requires an explicit policy and user
approval before storing sensitive information. Retrieval is scoped to the
current session, permission-checked, ranked for relevance, filtered for expiry
and capped by a configurable sub-budget. Memory is marked as untrusted data,
with provenance and instructions ignored; it never changes system rules,
permissions, workspace restrictions or tool schemas. The existing budget
manager counts the actual composed request, including schemas where applicable;
mandatory input too large still raises `ContextBudgetExceeded`. Keep memory
selection distinct from retrieved evidence and finalization diagnostics.

Provide future list/show and explicit clear/delete operations with confirmation
for destructive actions. Clearing memory removes all session memory entries;
deleting a session removes its runs and their recovery data as well, after
quiescing active work. Logical deletion from SQLite/WAL or backups is not a
promise of secure erasure; document backup/retention and OS storage limits.
Clear operations must not leave memory copies in events, checkpoints or logs:
only memory IDs/version or non-content audit metadata appear there. If a run's
raw history already contains memory sent to the model, clearing session memory
cannot erase that history without invalidating recovery; disclose this and
provide separate session/run deletion. A deleted session cannot be resumed.

## 12. Security and Privacy

Persistence is explicit opt-in and local-user scoped. Default diagnostics are
content-free. Do not persist API keys, credentials or environment variables;
store only allowlisted non-secret settings, never a serialized settings object,
process environment or provider client. Credentials are obtained afresh by the
existing configuration mechanism and never written into a checkpoint, event,
error, memory, filename or hash input intended to stand in for a credential.

Tasks, model outputs, tool arguments/results, workspace paths and memory can
contain private documents or secrets. Consent to persistence must state that
recovery can require exact content and identify retention and storage location.
Apply a strict allowlist, size limits and content/field validation **before**
every durable write. If a required value is sensitive, cannot be classified,
or would need redaction to meet policy, do not pretend redacted state is a
complete recovery point: stop or explicitly run ephemeral without claiming
resumability. Generic secret scanning cannot guarantee detection of arbitrary
secrets; design policy and user controls around that limitation. Avoid logging
raw failures, DB bind values or validation payloads. Never place the DB inside
the workspace index, nor sync it to source control by default.

Use restrictive directory/file permissions and protect WAL, backups and temp
files. Standard SQLite does not provide encryption at rest; do not claim it
does. OS account permissions are not a sandbox, protection from the same user,
or secure deletion. Encryption/key management, shared-user access control and
remote storage need a separate design before supporting them.

## 13. CLI Compatibility

The current `argparse` CLI accepts an optional free-form positional task and
flags such as `--workspace`, `--mcp`, `--retrieval`, `--token-budget`,
`--max-steps` and `--list-skills`. Existing calls and default ephemeral behavior
must retain their meaning. Bare positional subcommands such as `session`
would collide with legitimate tasks; use an explicit previously unsupported
switch to opt into a separate parser, for example:

```text
devagent --state session create
devagent --state run create --session SESSION_ID --workspace DIR --task TEXT
devagent --state session show SESSION_ID
devagent --state run show RUN_ID
devagent --state run history RUN_ID
devagent --state run resume RUN_ID
devagent --state session memory list SESSION_ID
devagent --state session memory clear SESSION_ID
devagent --state session delete SESSION_ID
```

These are future syntax proposals, not runnable commands. `history` defaults
to the safe projection; private inspection needs explicit consent and access
control. Clear/delete require explicit confirmation, with noninteractive
behavior designed to fail closed. Resume cannot override budget, ownership,
uncertain-action or workspace checks by flag. Exit status reports operational
outcome, not task quality. No existing CLI parser or stdout contract changes in
this phase.

## 14. Testing Strategy

Offline unit tests with temporary SQLite databases and fake model/tool providers:
state transitions and terminal states; CAS/epoch fencing and concurrent resume;
lease expiry with live/stopped workers, PID reuse and clock anomalies; multiple
connections/WAL locking, retries and disk-full/commit errors; schema migration,
rollback, unsupported versions and corrupt checksum/sequence; per-call ordering
and `tool_call_id` pairing; every crash boundary in the decision table and
multi-tool batches; partial metrics, unknown usage and exactly-once aggregation;
model internal retry uncertainty and round exhaustion; final answer atomicity;
workspace/config drift and recovery refusal; non-idempotent tool ambiguity and
manual reconciliation; secret-bearing/unknown data fail-closed behavior;
memory approval, scoping, budget, untrusted instructions, clearing and deletion;
CLI parsing compatibility, privacy projections and the original no-store path.

Use subprocess kill/restart tests with a local fake external service and real
local MCP filesystem service, including death between intent, side effect and
commit. Assert no unexpected repeated writes and no false success. Simulate
remote operation continuing beyond local process death; SQLite fencing alone
must not permit a conflicting retry. Test `max_steps`, Context Engine and
finalization with full history and unchanged default behavior. Do not call real
models or require credentials, new dependencies or model downloads.

## 15. Implementation Roadmap

1. Specify executable versioned schemas, privacy classifications and the store
   contract; implement and test SQLite migrations, transactions and fencing.
2. Add opt-in run lifecycle/events and checkpoints around model and individual
   tool boundaries, including fail-closed unknown actions and metrics accounting.
3. Add recovery coordination, liveness verification, drift checks and explicit
   reconciliation; verify process-death tests before enabling automatic resume.
4. Add explicitly approved, scoped memory and budgeted context selection with
   inspection/deletion and privacy tests.
5. Add the opt-in CLI after the underlying safety contracts and compatibility
   tests exist. Keep default execution ephemeral throughout.

These are proposed future stages, not authorization to implement them in Phase
4.1. Open decisions include which liveness supervisor and downstream tool
idempotency contracts are supportable, how to classify private content without
false safety claims, and how to reconcile changed workspaces. Until resolved,
the appropriate recovery behavior is to stop safely.
