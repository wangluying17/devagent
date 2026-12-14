import argparse
import json
import sys

from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import anyio

from devagent.config import load_settings
from devagent.context.engine import create_context_engine

from devagent.memory.models import RunStatus
from devagent.memory.recovery_config import text_fingerprint
from devagent.memory.recovery_model import recover_model_operations
from devagent.memory.recovery_plan import _read_event_history
from devagent.memory.recovery_takeover import TakeoverApproval
from devagent.memory.recovery_tools import recover_tool_operations
from devagent.memory.sqlite_store import SQLiteStore

from devagent.providers.deepseek import DeepSeekProvider

from devagent.runtime.errors import iter_leaf_errors
from devagent.runtime.harness import (
    ExecutionFailure,
    resolve_skill,
    build_system_prompt,
    run_local_agent,
    run_mcp_agent,
)
from devagent.runtime.persistence import PersistenceOptions

from devagent.tools.registry import create_registry


MAX_APPROVAL_BYTES = 16 * 1024

TERMINAL_STATES = {
    RunStatus.COMPLETED,
    RunStatus.FAILED,
}

SAFE_CURSORS = {
    "before_model",
    "tools_pending",
    "tool_results_committed",
}


class StateCLIError(RuntimeError):
    """safe user-facing state command error."""


def _now():
    return datetime.now(timezone.utc)


def _uuid(value):
    try:
        result = UUID(value)

        if result.int == 0:
            raise ValueError

        return result

    except (ValueError, TypeError, AttributeError):
        raise argparse.ArgumentTypeError(
            "invalid UUID"
        ) from None


def _print_json(value):
    print(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )


def _existing_store(path):
    # never create a database through a query command
    database = Path(path).resolve()

    if not database.is_file():
        raise StateCLIError(
            "state database does not exist"
        )

    return SQLiteStore(database)


def _run_summary(run):
    return {
        "run_id": str(run.run_id),
        "session_id": str(run.session_id),
        "status": run.status.value,
        "version": run.version,
        "owner_id": (
            str(run.owner_id)
            if run.owner_id is not None
            else None
        ),
        "owner_epoch": run.owner_epoch,
        "lease_until": (
            run.lease_until.isoformat()
            if run.lease_until is not None
            else None
        ),
        "max_steps": run.max_steps,
        "attempted_model_rounds": (
            run.attempted_model_rounds
        ),
        "completed_model_rounds": (
            run.completed_model_rounds
        ),
        "remaining_model_rounds": (
            run.max_steps
            - run.attempted_model_rounds
        ),
        "committed_tool_results": (
            run.committed_tool_results
        ),
        "provider": run.execution_config.provider,
        "model": run.execution_config.model,
        "retrieval": run.execution_config.retrieval,
        "tool_mode": run.execution_config.tool_mode,
        "skill": run.execution_config.skill,
        "created_at": run.created_at.isoformat(),
        "updated_at": run.updated_at.isoformat(),
    }


def _checkpoint_summary(checkpoint):
    if checkpoint is None:
        return None

    return {
        "checkpoint_id": str(
            checkpoint.checkpoint_id
        ),
        "through_seq": checkpoint.through_seq,
        "run_version": checkpoint.run_version,
        "cursor": checkpoint.execution_cursor,
        "pending_tools": len(
            checkpoint.pending_tools
        ),
        "committed_model_responses": len(
            checkpoint.committed_model_responses
        ),
        "committed_tool_results": len(
            checkpoint.committed_tool_results
        ),
        "has_in_flight_operation": (
            checkpoint.in_flight_operation_id
            is not None
        ),
        "has_workspace_fingerprint": (
            checkpoint.workspace_fingerprint
            is not None
        ),
    }


def _recovery_precheck(
    store,
    run,
    checkpoint,
):
    # inspect durable state without authorizing execution
    blockers = []

    if run.status in TERMINAL_STATES:
        return ["terminal_run"]

    if run.status not in {
        RunStatus.RUNNING,
        RunStatus.INTERRUPTED,
    }:
        blockers.append(
            "unsupported_takeover_status"
        )

    if (
        run.owner_id is None
        or run.owner_epoch <= 0
        or run.lease_until is None
    ):
        blockers.append("invalid_ownership")

    elif run.lease_until > _now():
        blockers.append("active_lease")

    if checkpoint is None:
        blockers.append("missing_checkpoint")
        return blockers

    latest = store.latest_event(
        run.run_id
    )

    if (
        latest is None
        or latest.seq != checkpoint.through_seq
        or checkpoint.run_version != run.version
        or checkpoint.run_status != run.status
    ):
        blockers.append("stale_checkpoint")
        return blockers

    events = _read_event_history(
        store,
        run.run_id,
        last_sequence=checkpoint.through_seq,
        page_size=100,
        max_events=10000,
    )

    model_report = recover_model_operations(
        run=run,
        checkpoint=checkpoint,
        events=events,
    )

    tool_report = recover_tool_operations(
        run=run,
        checkpoint=checkpoint,
        events=events,
    )

    if model_report.requires_reconciliation:
        blockers.append("unknown_model_outcome")

    if tool_report.requires_reconciliation:
        blockers.append("unknown_tool_outcome")

    if tool_report.failed_tools:
        blockers.append("failed_tool_review")

    if model_report.budget.exhausted:
        blockers.append("model_budget_exhausted")

    if (
        checkpoint.execution_cursor
        not in SAFE_CURSORS
    ):
        blockers.append(
            "unsupported_execution_boundary"
        )

    if checkpoint.workspace_fingerprint is None:
        blockers.append(
            "missing_workspace_fingerprint"
        )

    manifest = checkpoint.fingerprint_manifest

    if not manifest.get("system_prompt_digest"):
        blockers.append(
            "missing_system_prompt_digest"
        )

    if not manifest.get("tool_schema_digest"):
        blockers.append(
            "missing_tool_schema_digest"
        )

    if (
        run.execution_config.skill is not None
        and not manifest.get("skill_digest")
    ):
        blockers.append("missing_skill_digest")

    if (
        run.execution_config.retrieval
        in {"embedding", "hybrid"}
        and not manifest.get("embedding_model")
    ):
        blockers.append(
            "missing_embedding_identity"
        )

    return blockers


def _approval_template(run, checkpoint):
    # create an unapproved template, not an authorization
    return {
        "run_id": str(run.run_id),
        "run_version": run.version,
        "previous_owner_id": str(
            run.owner_id
        ),
        "previous_owner_epoch": run.owner_epoch,
        "checkpoint_id": str(
            checkpoint.checkpoint_id
        ),
        "through_seq": checkpoint.through_seq,
        "new_owner_id": str(uuid4()),
        "approved_until": None,
        "executor_quiescence": "",
        "external_operations_quiescence": "",
        "uncertain_side_effects": "",
    }


def _reject_duplicate_keys(pairs):
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError(
                "duplicate approval field"
            )

        result[key] = value

    return result


def _load_approval(path):
    # parse bounded JSON without exposing file contents
    try:
        with Path(path).open("rb") as stream:
            raw = stream.read(
                MAX_APPROVAL_BYTES + 1
            )

        if len(raw) > MAX_APPROVAL_BYTES:
            raise ValueError(
                "approval file too large"
            )

        data = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=(
                _reject_duplicate_keys
            ),
        )

        expected = {
            item.name
            for item in fields(TakeoverApproval)
        }

        if (
            type(data) is not dict
            or set(data) != expected
        ):
            raise ValueError(
                "invalid approval fields"
            )

        for name in (
            "run_id",
            "previous_owner_id",
            "checkpoint_id",
            "new_owner_id",
        ):
            data[name] = UUID(data[name])

        data["approved_until"] = (
            datetime.fromisoformat(
                data["approved_until"]
            )
        )

        return TakeoverApproval(**data)

    except (
        OSError,
        TypeError,
        ValueError,
        AttributeError,
        UnicodeError,
        RecursionError,
    ):
        raise StateCLIError(
            "invalid or incomplete takeover approval"
        ) from None


def _validate_approval_binding(
    approval,
    run,
    checkpoint,
):
    if (
        checkpoint is None
        or approval.run_id != run.run_id
        or approval.run_version != run.version
        or approval.previous_owner_id != run.owner_id
        or approval.previous_owner_epoch != run.owner_epoch
        or approval.checkpoint_id != checkpoint.checkpoint_id
        or approval.through_seq != checkpoint.through_seq
    ):
        raise StateCLIError(
            "takeover approval does not match current state"
        )

    if approval.approved_until <= _now():
        raise StateCLIError(
            "takeover approval has expired"
        )


def _embedding_identity(mode):
    if mode not in {
        "embedding",
        "hybrid",
    }:
        return None

    from devagent.context.embeddings import (
        DEFAULT_EMBEDDING_MODEL,
        DEFAULT_MODEL_REVISION,
    )

    return (
        f"{DEFAULT_EMBEDDING_MODEL}"
        f"@{DEFAULT_MODEL_REVISION}"
    )


def _print_result(result):
    from devagent.cli import (
        print_metrics,
        print_tool_diagnostics,
    )

    # keep answer on stdout and diagnostics on stderr
    print(result.answer)

    print(
        f"Session ID: {result.session_id}",
        file=sys.stderr,
    )

    print(
        f"Run ID: {result.run_id}",
        file=sys.stderr,
    )

    print(
        f"Model rounds: {result.steps}",
        file=sys.stderr,
    )

    print_metrics(result)
    print_tool_diagnostics(result)


def _report_execution_failure(error):
    from devagent.cli import print_error

    print_error(error)

    printed = set()

    for leaf in iter_leaf_errors(error):
        if not isinstance(
            leaf,
            ExecutionFailure,
        ):
            continue

        result = leaf.result

        if (
            result.run_id is None
            or result.run_id in printed
        ):
            continue

        printed.add(result.run_id)

        print(
            f"Session ID: {result.session_id}",
            file=sys.stderr,
        )

        print(
            f"Run ID: {result.run_id}",
            file=sys.stderr,
        )

        print(
            "Inspect the last durable checkpoint "
            "before attempting recovery.",
            file=sys.stderr,
        )


def _execute(
    args,
    *,
    original_run=None,
    approval=None,
):
    resuming = original_run is not None

    # restore execution parameters from the persisted run
    if resuming:
        original_config = (
            original_run.execution_config
        )

        task = original_run.task
        workspace = original_run.workspace
        max_steps = original_run.max_steps
        retrieval = original_config.retrieval
        token_budget = original_config.token_budget

        skill_name = original_config.skill
        auto_skill = False

        tool_mode = original_config.tool_mode
        session_id = None

    else:
        task = args.task
        workspace = args.workspace
        max_steps = args.max_steps
        retrieval = args.retrieval
        token_budget = args.token_budget

        skill_name = args.skill
        auto_skill = args.auto_skill

        tool_mode = (
            "mcp"
            if args.mcp
            else "local"
        )

        session_id = args.session_id

    if not task.strip():
        raise StateCLIError(
            "task cannot be empty"
        )

    if max_steps <= 0:
        raise StateCLIError(
            "max_steps must be positive"
        )

    if (
        token_budget is not None
        and token_budget <= 2048
    ):
        raise StateCLIError(
            "token budget must exceed 2048"
        )

    workspace = Path(workspace).resolve()

    if not workspace.is_dir():
        raise StateCLIError(
            "workspace does not exist"
        )

    database = Path(args.state_db).resolve()

    if database.is_relative_to(workspace):
        raise StateCLIError(
            "state database must be outside workspace"
        )

    if session_id is not None:
        with _existing_store(database) as store:
            store.get_session(session_id)

    settings = load_settings()

    # limit persistent CLI to the known provider endpoint
    if (
        settings.base_url.rstrip("/")
        != "https://api.deepseek.com"
    ):
        raise StateCLIError(
            "persistent mode requires the official DeepSeek endpoint"
        )

    if resuming and (
        original_config.provider != "deepseek"
        or original_config.model != settings.model
    ):
        raise StateCLIError(
            "current provider or model does not match original run"
        )

    # resolve the current trusted skill instead of reusing old instructions
    skill = resolve_skill(
        task=task,
        skills_dir=args.skills_dir,
        skill_name=skill_name,
        auto_skill=auto_skill,
    )

    system_prompt = build_system_prompt(skill)

    actual_skill = (
        skill.metadata.name
        if skill is not None
        else None
    )

    skill_digest = (
        text_fingerprint(
            skill.instructions
        )
        if skill is not None
        else None
    )

    embedding_model = _embedding_identity(
        retrieval
    )

    # rebuild the current runtime configuration
    context_engine = create_context_engine(
        workspace=workspace,
        mode=retrieval,
        token_budget=token_budget,
    )

    # disable hidden retries for persistent model requests
    provider = DeepSeekProvider(
        settings,
        max_retries=0,
    )

    options = PersistenceOptions(
        database=database,
        workspace=workspace,
        provider="deepseek",
        model=settings.model,
        allow_sensitive=args.allow_sensitive,
        tool_mode=tool_mode,
        session_id=session_id,
        skill_identifier=actual_skill,
        skill_digest=skill_digest,
        embedding_model=embedding_model,
        approval=approval,
    )

    if tool_mode == "mcp":
        result = anyio.run(
            run_mcp_agent,
            provider,
            workspace,
            task,
            max_steps,
            system_prompt,
            context_engine,
            options,
        )

    else:
        registry = create_registry(workspace)

        result = run_local_agent(
            provider=provider,
            registry=registry,
            task=task,
            max_steps=max_steps,
            system_prompt=system_prompt,
            context_engine=context_engine,
            persistence=options,
        )

    _print_result(result)

    return 0


def _list_sessions(args):
    with _existing_store(
        args.state_db
    ) as store:

        sessions = store.list_sessions()

        output = [
            {
                "session_id": str(
                    session.session_id
                ),
                "created_at": (
                    session.created_at.isoformat()
                ),
                "updated_at": (
                    session.updated_at.isoformat()
                ),
                "retention_policy": (
                    session.retention_policy
                ),
                "privacy_policy": (
                    session.privacy_policy
                ),
            }
            for session in sessions
        ]

    _print_json(output)

    return 0


def _list_runs(args):
    with _existing_store(
        args.state_db
    ) as store:

        store.get_session(
            args.session_id
        )

        output = [
            _run_summary(run)
            for run in store.list_runs(
                args.session_id
            )
        ]

    _print_json(output)

    return 0


def _inspect_run(args):
    with _existing_store(
        args.state_db
    ) as store:

        with store.transaction():
            run = store.get_run(
                args.run_id
            )

            checkpoint = store.latest_checkpoint(
                args.run_id
            )

            blockers = _recovery_precheck(
                store,
                run,
                checkpoint,
            )

            output = _run_summary(run)

            output["checkpoint"] = (
                _checkpoint_summary(checkpoint)
            )

            output["recovery_precheck"] = {
                "blockers": blockers,
                "takeover_candidate": not blockers,
                "environment_revalidated": False,
                "execution_authorized": False,
            }

            output["approval_template"] = (
                _approval_template(
                    run,
                    checkpoint,
                )
                if not blockers
                else None
            )

    _print_json(output)

    return 0


def _read_answer(args):
    # explicitly requested terminal answer retrieval
    with _existing_store(
        args.state_db
    ) as store:

        with store.transaction():
            run = store.get_run(
                args.run_id
            )

            checkpoint = store.latest_checkpoint(
                args.run_id
            )

            latest = store.latest_event(
                args.run_id
            )

            if (
                run.status != RunStatus.COMPLETED
                or checkpoint is None
                or checkpoint.run_version != run.version
                or checkpoint.run_status != run.status
                or checkpoint.execution_cursor
                != "final_answer"
                or latest is None
                or latest.seq != checkpoint.through_seq
            ):
                raise StateCLIError(
                    "no committed final answer is available"
                )

            response = (
                checkpoint.committed_model_responses[-1]
            )

            answer = response["content"]

    print(answer)

    return 0


def _resume_run(args):
    approval = _load_approval(
        args.approval_file
    )

    if approval.run_id != args.run_id:
        raise StateCLIError(
            "approval run identifier mismatch"
        )

    with _existing_store(
        args.state_db
    ) as store:

        with store.transaction():
            run = store.get_run(
                args.run_id
            )

            checkpoint = store.latest_checkpoint(
                args.run_id
            )

            _validate_approval_binding(
                approval,
                run,
                checkpoint,
            )

            blockers = _recovery_precheck(
                store,
                run,
                checkpoint,
            )

            if blockers:
                raise StateCLIError(
                    "recovery blocked: "
                    + ", ".join(blockers)
                )

    # the runtime revalidates configuration, workspace and CAS
    return _execute(
        args,
        original_run=run,
        approval=approval,
    )


def build_parser():
    parser = argparse.ArgumentParser(
        prog="devagent state",
        description=(
            "Persistent execution and recovery management"
        ),
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    def database_argument(command):
        command.add_argument(
            "--state-db",
            required=True,
            help="Path to the local execution database",
        )

    def consent_argument(command):
        command.add_argument(
            "--allow-sensitive",
            action="store_true",
            required=True,
            help=(
                "Allow local persistence of task, "
                "prompt, evidence and execution history"
            ),
        )

    run = commands.add_parser(
        "run",
        help="Start a persistent execution",
    )

    database_argument(run)
    consent_argument(run)

    run.add_argument("task")

    run.add_argument(
        "--workspace",
        required=True,
    )

    run.add_argument(
        "--session-id",
        type=_uuid,
    )

    run.add_argument(
        "--max-steps",
        type=int,
        default=8,
    )

    run.add_argument(
        "--mcp",
        action="store_true",
    )

    run.add_argument(
        "--retrieval",
        choices=[
            "none",
            "bm25",
            "embedding",
            "hybrid",
        ],
        default="none",
    )

    run.add_argument(
        "--token-budget",
        type=int,
    )

    run.add_argument(
        "--skills-dir",
        default="skills",
    )

    skill_group = run.add_mutually_exclusive_group()

    skill_group.add_argument("--skill")

    skill_group.add_argument(
        "--auto-skill",
        action="store_true",
    )

    sessions = commands.add_parser(
        "sessions",
        help="List persisted sessions",
    )

    database_argument(sessions)

    runs = commands.add_parser(
        "runs",
        help="List runs for a session",
    )

    database_argument(runs)

    runs.add_argument(
        "session_id",
        type=_uuid,
    )

    inspect = commands.add_parser(
        "inspect",
        help="Inspect a run and recovery metadata",
    )

    database_argument(inspect)

    inspect.add_argument(
        "run_id",
        type=_uuid,
    )

    answer = commands.add_parser(
        "answer",
        help="Read a committed final answer",
    )

    database_argument(answer)

    answer.add_argument(
        "run_id",
        type=_uuid,
    )

    resume = commands.add_parser(
        "resume",
        help="Resume an approved interrupted execution",
    )

    database_argument(resume)
    consent_argument(resume)

    resume.add_argument(
        "run_id",
        type=_uuid,
    )

    resume.add_argument(
        "--approval-file",
        required=True,
    )

    resume.add_argument(
        "--skills-dir",
        default="skills",
    )

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    handlers = {
        "run": _execute,
        "sessions": _list_sessions,
        "runs": _list_runs,
        "inspect": _inspect_run,
        "answer": _read_answer,
        "resume": _resume_run,
    }

    try:
        return handlers[args.command](args)

    except StateCLIError as error:
        print(
            f"Error: {error}",
            file=sys.stderr,
        )

        return 1

    except KeyboardInterrupt:
        print(
            "Execution interrupted. Inspect persisted state.",
            file=sys.stderr,
        )

        return 130

    except Exception as error:
        _report_execution_failure(error)

        return 1