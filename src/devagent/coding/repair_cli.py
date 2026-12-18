"""Interactive CLI for bounded coding agent repair."""

import argparse
import json
import sys
import unicodedata

from collections import Counter
from pathlib import Path
from time import monotonic
from uuid import uuid4

from devagent.coding.approval import ApprovalGate
from devagent.coding.approved_actions import (
    ApprovedCodingActions,
    PatchApproval,
    TestApproval,
)
from devagent.coding.models import CodingMode
from devagent.coding.proposer import (
    ModelPatchProposer,
    StructuredModelPatchProposer,
    ProposalError,
    validate_editable_path,
)
from devagent.coding.repair import RepairLoop


def safe_terminal_text(value: str) -> str:
    """Escape untrusted terminal control characters."""

    result = []

    for char in str(value):

        if char == "\n":
            result.append(char)

        elif unicodedata.category(char).startswith("C"):

            if ord(char) <= 0xffff:
                result.append(
                    f"\\u{ord(char):04x}"
                )
            else:
                result.append(
                    f"\\U{ord(char):08x}"
                )

        else:
            result.append(char)

    return "".join(result)


def _is_interactive() -> bool:

    return (
        sys.stdin.isatty()
        and sys.stderr.isatty()
    )


def _confirm(prompt: str) -> bool:
    """Request explicit approval through a terminal."""

    print(
        prompt,
        end="",
        file=sys.stderr,
        flush=True,
    )

    answer = sys.stdin.readline()

    return (
        answer.strip().lower()
        == "y"
    )


def human_reviewer(plan) -> bool:
    """Display an operation before accepting approval."""

    request = plan.request

    print(
        "\n=== Approval Required ===",
        file=sys.stderr,
    )

    print(
        "Request:",
        request.request_id,
        file=sys.stderr,
    )

    print(
        "Operation:",
        request.action.value,
        file=sys.stderr,
    )

    print(
        "Workspace:",
        safe_terminal_text(
            request.workspace
        ),
        file=sys.stderr,
    )

    print(
        "Digest:",
        request.digest,
        file=sys.stderr,
    )

    if isinstance(plan, PatchApproval):

        print(
            "\nProposed patch:",
            file=sys.stderr,
        )

        print(
            safe_terminal_text(
                plan.diff
            ),
            file=sys.stderr,
        )

        print(
            "Preview digest:",
            plan.preview_digest,
            file=sys.stderr,
        )

    elif isinstance(plan, TestApproval):

        print(
            "Command: pytest",
            file=sys.stderr,
        )

        print(
            "Timeout:",
            plan.timeout_seconds,
            file=sys.stderr,
        )

        print(
            "Memory limit:",
            plan.memory_mb,
            file=sys.stderr,
        )

        print(
            "Output limit:",
            plan.max_output_bytes,
            file=sys.stderr,
        )

        print(
            "Source digest:",
            plan.source_digest,
            file=sys.stderr,
        )

    else:

        return False

    return _confirm(
        "Approve this operation? [y/N]: "
    )


class MeteredProvider:
    """Track observed usage without inventing missing values."""

    def __init__(
        self,
        provider_factory,
    ):

        self.provider_factory = provider_factory
        self.provider = None
        self.last_usage = None

        self.attempted = 0
        self.complete_usage = 0

        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0

    @staticmethod
    def _last_usage(provider):

        try:
            return getattr(
                provider,
                "last_usage",
                None,
            )

        except Exception:

            return None

    def _record_usage(self, usage):

        if usage is None:
            return

        names = (
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
        )

        try:

            if isinstance(usage, dict):

                values = [
                    usage.get(name)
                    for name in names
                ]

            else:

                values = [
                    getattr(
                        usage,
                        name,
                        None,
                    )
                    for name in names
                ]

        except Exception:

            return

        if any(
            type(value) is not int
            or value < 0
            for value in values
        ):

            return

        prompt, completion, total = values

        if prompt + completion != total:

            return

        self.complete_usage += 1

        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += total

    def complete(
        self,
        messages,
        *,
        tools=None,
        tool_choice=None,
    ):

        self.last_usage = None

        if (
            tools is not None
            or tool_choice is not None
        ):

            raise RuntimeError(
                "repair provider cannot execute tools"
            )

        # initialize only when a proposal is required
        if self.provider is None:

            self.provider = (
                self.provider_factory()
            )

        previous_usage = self._last_usage(
            self.provider
        )

        self.attempted += 1

        try:

            return self.provider.complete(
                messages,
                tools=None,
                tool_choice=None,
            )

        finally:

            usage = self._last_usage(
                self.provider
            )

            # do not reuse usage from a previous request
            if (
                usage is not None
                and usage is not previous_usage
            ):

                previous_complete = (
                    self.complete_usage
                )

                self._record_usage(usage)

                # expose only newly observed valid usage
                if self.complete_usage > previous_complete:

                    self.last_usage = usage

    def summary(self) -> dict:

        has_usage = (
            self.complete_usage > 0
        )

        complete = (
            self.attempted > 0
            and self.attempted
            == self.complete_usage
        )

        return {
            "attempted": self.attempted,

            "complete": self.complete_usage,

            "known_prompt_tokens": (
                self.prompt_tokens
                if has_usage
                else None
            ),

            "known_completion_tokens": (
                self.completion_tokens
                if has_usage
                else None
            ),

            "known_total_tokens": (
                self.total_tokens
                if has_usage
                else None
            ),

            "actual_prompt_tokens": (
                self.prompt_tokens
                if complete
                else None
            ),

            "actual_completion_tokens": (
                self.completion_tokens
                if complete
                else None
            ),

            "actual_total_tokens": (
                self.total_tokens
                if complete
                else None
            ),
        }


def suite_summary(suite):

    if suite is None:

        return None

    counts = Counter(
        case.outcome.value
        for case in suite.cases
    )

    return {
        "status": suite.status.value,
        "total_cases": len(suite.cases),
        "outcomes": dict(counts),
        "success": suite.success,
    }


def result_summary(
    result,
    gate,
    provider,
    proposal_format,
    elapsed,
):

    comparison = result.comparison

    return {
        "run_id": str(gate.run_id),

        "status": result.status.value,

        "reason": result.reason[:500],

        "proposal_format": proposal_format,

        "repair_verified": (
            result.repair_verified
        ),

        "model_attempts": (
            result.model_attempts
        ),

        "applied_patches": (
            result.applied_patches
        ),

        "write_attempted": (
            result.write_attempted
        ),

        "baseline": suite_summary(
            result.baseline
        ),

        "latest": suite_summary(
            result.latest
        ),

        "comparison": (
            {
                "fixed": len(
                    comparison.fixed
                ),

                "regressed": len(
                    comparison.regressed
                ),

                "removed": len(
                    comparison.removed
                ),

                "added": len(
                    comparison.added
                ),

                "same_image": (
                    comparison.same_image
                ),
            }

            if comparison is not None
            else None
        ),

        "api_usage": provider.summary(),

        "approval_states": dict(
            Counter(
                event.state.value
                for event in gate.audit_events()
            )
        ),

        "elapsed_seconds": round(
            elapsed,
            6,
        ),
    }

def multi_agent_summary(result):
    """Return safe orchestration metadata without raw evidence."""

    return {
        "proposal_attempts": [
            {
                "attempt": item.attempt,

                "workflow_id": (
                    str(item.workflow_id)
                    if item.workflow_id is not None
                    else None
                ),

                "status": item.status.value,

                "dispatch_order": list(
                    item.dispatch_order
                ),

                "message_count": (
                    item.message_count
                ),

                "artifact_count": (
                    item.artifact_count
                ),
            }

            for item in result.proposal_attempts
        ],

        "review_rejections": (
            result.review_rejections
        ),

        "budget_denials": (
            result.budget_denials
        ),

        "tester_status": (
            result.tester_status
        ),

        "role_usage": result.usage,
    }
def emit_summary(
    payload,
    *,
    json_output,
):

    if json_output:

        print(
            json.dumps(
                payload,
                indent=2,
                ensure_ascii=False,
            )
        )

        return

    print("\n=== Repair Summary ===")
    print(
        "Strategy:",
        payload.get("strategy", "single"),
    )

    print(
        "Maximum model calls:",
        payload.get("model_call_limit"),
    )

    print(
        "Run:",
        payload["run_id"],
    )

    print(
        "Status:",
        payload["status"],
    )

    print(
        "Reason:",
        safe_terminal_text(
            payload["reason"]
        ),
    )

    print(
        "Proposal format:",
        payload["proposal_format"],
    )

    print(
        "Repair verified:",
        payload["repair_verified"],
    )

    print(
        "Model attempts:",
        payload["model_attempts"],
    )

    print(
        "Applied patches:",
        payload["applied_patches"],
    )

    print(
        "Write attempted:",
        payload["write_attempted"],
    )

    for name in (
        "baseline",
        "latest",
    ):

        suite = payload.get(name)

        print(
            f"{name.capitalize()}:",
            (
                json.dumps(suite)
                if suite is not None
                else "unavailable"
            ),
        )

    usage = payload["api_usage"]

    print(
        "API usage coverage:",
        f"{usage['complete']}/"
        f"{usage['attempted']}",
    )

    print(
        "Actual API total tokens:",
        (
            usage["actual_total_tokens"]
            if usage["actual_total_tokens"]
            is not None
            else "unavailable"
        ),
    )

    print(
        "Known API total tokens:",
        (
            usage["known_total_tokens"]
            if usage["known_total_tokens"]
            is not None
            else "unavailable"
        ),
    )

    print(
        "Approval states:",
        payload["approval_states"],
    )

    print(
        "Elapsed seconds:",
        payload["elapsed_seconds"],
    )
    if payload.get("multi_agent") is not None:

        print(
            "\n=== Multi-Agent Orchestration ==="
        )

        print(
            json.dumps(
                payload["multi_agent"],
                indent=2,
                ensure_ascii=True,
            )
        )


def main(
    argv: list[str] | None = None,
    *,
    provider_factory,
) -> int:

    parser = argparse.ArgumentParser(
        prog="devagent repair",
        description=(
            "Repair Python source files with "
            "human approval and Docker test verification."
        ),
    )

    parser.add_argument(
        "task",
        help="Repair task description",
    )

    parser.add_argument(
        "--workspace",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--editable",
        action="append",
        required=True,
        help=(
            "Allowed relative Python source path; "
            "may be specified multiple times"
        ),
    )

    parser.add_argument(
        "--max-attempts",
        type=int,
        choices=range(1, 6),
        default=3,
    )

    parser.add_argument(
        "--proposal-format",
        choices=[
            "structured",
            "diff",
        ],
        default="structured",
    )
    parser.add_argument(
        "--strategy",
        choices=[
            "single",
            "multi",
        ],
        default="single",
        help=(
            "Repair architecture "
           "(default: single)"
        ),
    )

    parser.add_argument(
        "--max-model-calls",
        type=int,
        choices=range(1, 17),
        default=None,
        help=(
            "Shared model call limit for multi-agent "
            "repair (default: 3 * max_attempts + 1)"
        ),
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="emit a JSON execution summary",
    )

    args = parser.parse_args(argv)

    if args.strategy == "multi" and args.proposal_format != "structured":
        parser.error("multi-agent repair requires structured proposals")

    if args.strategy == "single" and args.max_model_calls is not None:
        parser.error("--max-model-calls requires --strategy multi")

    model_call_limit = (
        args.max_attempts
        if args.strategy == "single"
        else (
            args.max_model_calls
            if args.max_model_calls is not None
            else 3 * args.max_attempts + 1
        )
    )

    if (
        not args.task.strip()
        or len(
            args.task.encode("utf-8")
        ) > 4096
    ):

        parser.error("invalid repair task")

    if (
        len(args.editable) > 10
        or len(set(args.editable))
        != len(args.editable)
    ):

        parser.error(
            "expected 1 to 10 unique editable paths"
        )

    try:

        workspace = (
            args.workspace
            .expanduser()
            .resolve(strict=True)
        )

        if not workspace.is_dir():

            parser.error(
                "workspace must be a directory"
            )

        editable_files = tuple(
            validate_editable_path(path)
            for path in args.editable
        )

        if any(
            not (
                workspace / path
            ).is_file()
            for path in editable_files
        ):

            parser.error(
                "editable file does not exist"
            )

    except (
        OSError,
        RuntimeError,
        ValueError,
        ProposalError,
    ):

        parser.error(
            "invalid workspace or editable path"
        )

    if not _is_interactive():

        parser.error(
            "repair requires an interactive terminal"
        )

    started = monotonic()

    gate = ApprovalGate(
        workspace,
        CodingMode.REPAIR,
        uuid4(),
    )

    actions = ApprovedCodingActions(
        gate
    )

    provider = MeteredProvider(
        provider_factory
    )

    multi_result = None

    print(
        "\n=== DevAgent Coding Repair ===",
        file=sys.stderr,
    )

    print(
        "Workspace:",
        safe_terminal_text(
            str(workspace)
        ),
        file=sys.stderr,
    )

    print(
        "Editable files:",
        editable_files,
        file=sys.stderr,
    )

    print(
        "Proposal format:",
        args.proposal_format,
        file=sys.stderr,
    )

    print(
        "Maximum attempts:",
        args.max_attempts,
        file=sys.stderr,
    )

    print("Strategy:", args.strategy, file=sys.stderr)
    print("Maximum model calls:", model_call_limit, file=sys.stderr)

    print(
        "\nThe task, allowed source code and bounded "
        "test feedback may be sent to the configured "
        "model provider.",
        file=sys.stderr,
    )

    print(
        "Use a trusted workspace without secrets. "
        "Approved patches modify the workspace directly. "
        "Automatic rollback is not available.",
        file=sys.stderr,
    )

    print(
        "Every patch and test execution requires approval.",
        file=sys.stderr,
    )

    try:

        if not _confirm(
            "Start repair? [y/N]: "
        ):

            print(
                "Repair cancelled",
                file=sys.stderr,
            )

            return 1

        if args.strategy == "multi":
            from devagent.orchestration.coding_workflow import (
                run_multi_agent_repair,
            )

            multi_result = run_multi_agent_repair(
                actions=actions,
                provider=provider,
                human_reviewer=human_reviewer,
                task=args.task,
                editable_files=editable_files,
                max_attempts=args.max_attempts,
                max_model_calls=model_call_limit,
            )
            result = multi_result.repair
        else:
            proposer_type = (
                StructuredModelPatchProposer
                if args.proposal_format == "structured"
                else ModelPatchProposer
            )
            proposer = proposer_type(provider)
            loop = RepairLoop(
                actions,
                proposer,
                human_reviewer,
                editable_files=editable_files,
                max_attempts=args.max_attempts,
            )
            result = loop.run(args.task)

    except KeyboardInterrupt:

        print(
            "\nRepair interrupted. "
            "Previously approved modifications "
            "may remain in the workspace.",
            file=sys.stderr,
        )

        return 130

    except Exception as error:

        print(
            "Repair execution error:",
            type(error).__name__,
            file=sys.stderr,
        )

        print(
            "Inspect the workspace before retrying.",
            file=sys.stderr,
        )

        return 1

    payload = result_summary(
        result,
        gate,
        provider,
        args.proposal_format,
        monotonic() - started,
    )

    payload["strategy"] = args.strategy
    payload["model_call_limit"] = model_call_limit
    if multi_result is not None:
        payload["multi_agent"] = multi_agent_summary(multi_result)

    emit_summary(
        payload,
        json_output=args.json,
    )

    if result.status.value in (
        "verified",
        "already_passing",
    ):

        return 0

    if result.write_attempted:

        print(
            "\nWarning: approved modifications "
            "may remain in the workspace. "
            "Review changes before continuing.",
            file=sys.stderr,
        )

    return 1
