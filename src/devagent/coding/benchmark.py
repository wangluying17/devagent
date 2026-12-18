"""Reproducible benchmark for bounded coding agent repair."""
import os

from devagent.coding.patch import PatchError
from collections import Counter
from dataclasses import dataclass, field
from difflib import unified_diff
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from textwrap import dedent
from time import monotonic
from uuid import uuid4

import ast
import json
import re
import shutil
import subprocess

from devagent.coding.approval import (
    ApprovalGate,
)
from devagent.coding.approved_actions import (
    ApprovedCodingActions,
    source_snapshot,
)
from devagent.coding.models import CodingMode
from devagent.coding.proposer import (
    ModelPatchProposer,
    StructuredModelPatchProposer,
)
from devagent.coding.repair import (
    RepairLoop,
)


def code(value: str) -> str:

    return dedent(value).strip("\n") + "\n"


@dataclass(frozen=True)
class BenchmarkTask:
    task_id: str
    description: str
    buggy_source: str
    reference_source: str
    public_tests: str
    holdout_tests: str


BENCHMARK_TASKS = (

    BenchmarkTask(
        task_id="addition",

        description=(
            "Fix addition so that it returns the sum "
            "of its two numeric arguments."
        ),

        buggy_source=code("""
            def add(a, b):
                return a - b
        """),

        reference_source=code("""
            def add(a, b):
                return a + b
        """),

        public_tests=code("""
            from solution import add

            def test_positive():
                assert add(2, 3) == 5

            def test_identity():
                assert add(4, 0) == 4
        """),

        holdout_tests=code("""
            from solution import add

            def test_negative():
                assert add(-3, -5) == -8

            def test_left_identity():
                assert add(0, -7) == -7

            def test_float():
                assert add(1.5, 2.25) == 3.75

            def test_mixed_sign():
                assert add(9, -4) == 5
        """),
    ),

    BenchmarkTask(
        task_id="stable_unique",

        description=(
            "Remove duplicate integers while preserving "
            "the order of their first occurrence."
        ),

        buggy_source=code("""
            def stable_unique(values):
                return sorted(set(values))
        """),

        reference_source=code("""
            def stable_unique(values):
                return list(dict.fromkeys(values))
        """),

        public_tests=code("""
            from solution import stable_unique

            def test_order():
                assert stable_unique([3, 1, 3, 2]) == [3, 1, 2]

            def test_empty():
                assert stable_unique([]) == []
        """),

        holdout_tests=code("""
            from solution import stable_unique

            def test_repeated():
                assert stable_unique([5, 5, 5]) == [5]

            def test_negative():
                values = [-1, -2, -1, 0]
                assert stable_unique(values) == [-1, -2, 0]

            def test_no_mutation():
                values = [4, 2, 4, 1]
                assert stable_unique(values) == [4, 2, 1]
                assert values == [4, 2, 4, 1]

            def test_all_unique():
                assert stable_unique([8, 6, 2]) == [8, 6, 2]
        """),
    ),

    BenchmarkTask(
        task_id="clamp",

        description=(
            "Clamp a numeric value to the inclusive "
            "range [low, high], assuming low <= high."
        ),

        buggy_source=code("""
            def clamp(value, low, high):
                return min(max(value, high), low)
        """),

        reference_source=code("""
            def clamp(value, low, high):
                return min(max(value, low), high)
        """),

        public_tests=code("""
            from solution import clamp

            def test_middle():
                assert clamp(5, 0, 10) == 5

            def test_below():
                assert clamp(-3, 0, 10) == 0
        """),

        holdout_tests=code("""
            from solution import clamp

            def test_above():
                assert clamp(20, 0, 10) == 10

            def test_boundaries():
                assert clamp(0, 0, 10) == 0
                assert clamp(10, 0, 10) == 10

            def test_negative_range():
                assert clamp(-5, -10, -2) == -5

            def test_float():
                assert clamp(2.5, 1.0, 3.0) == 2.5
        """),
    ),

    BenchmarkTask(
        task_id="binary_search",

        description=(
            "Return the first index of the target in a "
            "sorted integer list, or -1 if absent. "
            "Preserve logarithmic search complexity."
        ),

        buggy_source=code("""
            def binary_search(values, target):
                left = 0
                right = len(values) - 1

                while left <= right:
                    mid = (left + right) // 2

                    if values[mid] == target:
                        return mid

                    if values[mid] < target:
                        left = mid + 1
                    else:
                        right = mid - 1

                return -1
        """),

        reference_source=code("""
            def binary_search(values, target):
                left = 0
                right = len(values) - 1
                result = -1

                while left <= right:
                    mid = (left + right) // 2

                    if values[mid] == target:
                        result = mid
                        right = mid - 1
                    elif values[mid] < target:
                        left = mid + 1
                    else:
                        right = mid - 1

                return result
        """),

        public_tests=code("""
            from solution import binary_search

            def test_duplicates():
                assert binary_search([1, 2, 2, 2, 3], 2) == 1

            def test_absent():
                assert binary_search([1, 3, 5], 2) == -1
        """),

        holdout_tests=code("""
            from solution import binary_search

            def test_all_equal():
                assert binary_search([4] * 20, 4) == 0

            def test_empty():
                assert binary_search([], 1) == -1

            def test_edges():
                assert binary_search([1, 2, 3], 1) == 0
                assert binary_search([1, 2, 3], 3) == 2

            def test_negative():
                values = [-5, -3, -3, -1]
                assert binary_search(values, -3) == 1
        """),
    ),

    BenchmarkTask(
        task_id="nullable_mean",

        description=(
            "Calculate the arithmetic mean while ignoring "
            "None but retaining zero values. Return None "
            "when no numeric values remain."
        ),

        buggy_source=code("""
            def nullable_mean(values):
                valid = [value for value in values if value]

                if not valid:
                    return None

                return sum(valid) / len(valid)
        """),

        reference_source=code("""
            def nullable_mean(values):
                valid = [
                    value
                    for value in values
                    if value is not None
                ]

                if not valid:
                    return None

                return sum(valid) / len(valid)
        """),

        public_tests=code("""
            from solution import nullable_mean

            def test_zero():
                assert nullable_mean([0, 4, None]) == 2

            def test_all_none():
                assert nullable_mean([None, None]) is None
        """),

        holdout_tests=code("""
            from solution import nullable_mean

            def test_all_zero():
                assert nullable_mean([0, 0]) == 0

            def test_negative():
                assert nullable_mean([-4, 0, None]) == -2

            def test_empty():
                assert nullable_mean([]) is None

            def test_mixed():
                assert nullable_mean([2, None, 4, 0]) == 2
        """),
    ),

    BenchmarkTask(
        task_id="chunking",

        description=(
            "Split a list into consecutive chunks of the "
            "given positive size. Preserve all elements, "
            "and raise ValueError for non-positive sizes."
        ),

        buggy_source=code("""
            def chunk(values, size):
                if size <= 0:
                    raise ValueError("size must be positive")

                return [
                    values[i:i + size - 1]
                    for i in range(0, len(values), size)
                ]
        """),

        reference_source=code("""
            def chunk(values, size):
                if size <= 0:
                    raise ValueError("size must be positive")

                return [
                    values[i:i + size]
                    for i in range(0, len(values), size)
                ]
        """),

        public_tests=code("""
            from solution import chunk

            def test_normal():
                assert chunk([1, 2, 3], 2) == [[1, 2], [3]]

            def test_empty():
                assert chunk([], 2) == []
        """),

        holdout_tests=code("""
            import pytest
            from solution import chunk

            def test_single():
                assert chunk([1, 2, 3], 1) == [[1], [2], [3]]

            def test_large_size():
                assert chunk([1, 2], 10) == [[1, 2]]

            def test_exact():
                assert chunk([1, 2, 3, 4], 2) == [[1, 2], [3, 4]]

            def test_invalid_size():
                with pytest.raises(ValueError):
                    chunk([1, 2], 0)
        """),
    ),
)


@dataclass(frozen=True)
class ApiUsage:
    prompt: int
    completion: int
    total: int


def parse_cli_usage(
    stderr: str,
) -> ApiUsage | None:
    """Parse complete usage from a single CLI model round."""

    coverage = re.findall(
        r"^(Partial )?API usage coverage:"
        r"[ \t]*(\d+)/(\d+)"
        r"(?: rounds)?[ \t]*$",
        stderr,
        flags=re.MULTILINE,
    )

    if len(coverage) != 1:
        return None

    prefix, available, rounds = coverage[0]

    if (
        int(available) != 1
        or int(rounds) != 1
    ):
        return None

    label = (
        "Partial API"
        if prefix
        else "Actual API"
    )

    values = []

    for name in (
        "prompt",
        "completion",
        "total",
    ):

        matches = re.findall(
            rf"^{label} {name} tokens:"
            r"[ \t]*(\d+)[ \t]*$",
            stderr,
            flags=re.MULTILINE,
        )

        if len(matches) != 1:
            return None

        values.append(
            int(matches[0])
        )

    prompt, completion, total = values

    if prompt + completion != total:
        return None

    return ApiUsage(
        prompt=prompt,
        completion=completion,
        total=total,
    )


@dataclass
class UsageLedger:

    observations: list[
        ApiUsage | None
    ] = field(default_factory=list)

    model_seconds: float = 0.0

    @property
    def attempted(self) -> int:

        return len(
            self.observations
        )

    @property
    def complete(self) -> int:

        return sum(
            value is not None
            for value in self.observations
        )

    @property
    def known_total(self) -> int | None:

        if self.complete == 0:
            return None

        return sum(
            value.total
            for value in self.observations
            if value is not None
        )

    @property
    def actual_total(self) -> int | None:

        if (
            self.attempted == 0
            or self.attempted != self.complete
        ):
            return None

        return self.known_total

class BenchmarkActions(ApprovedCodingActions):
    """Provide opt-in diagnostics for synthetic benchmark patches."""

    def prepare_patch(self, diff):

        try:

            return super().prepare_patch(diff)

        except PatchError as error:

            if (
                os.environ.get(
                    "DEVAGENT_BENCHMARK_DEBUG"
                )
                == "1"
            ):

                print(
                    "\n=== Patch Validation Debug ==="
                )

                print(
                    "Error:",
                    repr(str(error)[:500]),
                )

                print(
                    "Proposed diff:",
                    repr(diff[:32768]),
                )

            raise

class ReferenceProposer:
    """Offline reference solution adapter."""

    def __init__(
        self,
        task: BenchmarkTask,
    ):
        self.task = task

    def propose(
        self,
        request,
    ) -> str:

        source = dict(
            request.sources
        )["solution.py"]

        return "".join(
            unified_diff(
                source.splitlines(
                    keepends=True
                ),
                self.task.reference_source.splitlines(
                    keepends=True
                ),
                fromfile="a/solution.py",
                tofile="b/solution.py",
            )
        )


class ReferenceSourceProvider:
    """Supply synthetic reference source without calling an external model."""

    def __init__(self, task: BenchmarkTask):
        self.task = task

    def complete(self, messages, tools=None, tool_choice=None):
        if tools is not None or tool_choice is not None:
            raise RuntimeError("tools are not permitted")
        return {
            "role": "assistant",
            "content": json.dumps(
                {
                    "path": "solution.py",
                    "source": self.task.reference_source,
                }
            ),
        }


class BenchmarkCliProvider:
    """Run a real proposal through the existing CLI."""

    def __init__(
        self,
        workspace: Path,
        ledger: UsageLedger,
    ):

        self.workspace = workspace
        self.ledger = ledger

        self.executable = shutil.which(
            "devagent"
        )

        if self.executable is None:
            raise RuntimeError(
                "devagent command unavailable"
            )

    def complete(
        self,
        messages,
        *,
        tools,
        tool_choice,
    ):

        if (
            tools is not None
            or tool_choice is not None
        ):
            raise RuntimeError(
                "tools are not permitted"
            )

        prompt = "\n\n".join(
            message["content"]
            for message in messages
        )

        index = len(
            self.ledger.observations
        )

        # unknown until complete usage is observed
        self.ledger.observations.append(
            None
        )

        started = monotonic()

        try:

            result = subprocess.run(
                [
                    self.executable,
                    prompt,
                    "--workspace",
                    str(self.workspace),
                    "--max-steps",
                    "1",
                    "--token-budget",
                    "12000",
                ],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )

            self.ledger.observations[index] = (
                parse_cli_usage(
                    result.stderr
                )
            )

            if result.returncode != 0:
                raise RuntimeError(
                    "proposal command failed"
                )

            return {
                "role": "assistant",
                "content": result.stdout,
            }

        finally:

            self.ledger.model_seconds += (
                monotonic() - started
            )


@dataclass(frozen=True)
class TrialRecord:
    task_id: str
    trial: int
    mode: str

    status: str
    repair_status: str | None
    holdout_status: str | None

    public_verified: bool
    verified: bool

    model_attempts: int
    applied_patches: int

    api_call_attempts: int
    api_usage_complete: int

    known_api_total_tokens: int | None
    actual_api_total_tokens: int | None

    elapsed_seconds: float
    model_seconds: float | None
    approval_seconds: float

    baseline_cases: int | None
    candidate_cases: int | None
    holdout_cases: int | None

    diagnostic: str
    proposal_format: str = "diff"
    strategy: str = "single"
    provider_backend: str = "cli"
    model_call_limit: int | None = None
    review_rejections: int | None = None
    budget_denials: int | None = None
    tester_status: str | None = None
    role_usage_json: str | None = None


def expected_nodeids(
    filename: str,
    source: str,
) -> set[str]:

    tree = ast.parse(source)

    return {
        f"{filename}::{node.name}"
        for node in tree.body
        if isinstance(
            node,
            ast.FunctionDef,
        )
        and node.name.startswith("test_")
    }


def matches_test_set(
    suite,
    expected,
) -> bool:

    if suite is None:
        return False

    nodeids = [
        case.nodeid
        for case in suite.cases
    ]

    return (
        len(nodeids) == len(expected)
        and set(nodeids) == expected
    )


def evaluate_trial(
    task: BenchmarkTask,
    *,
    trial: int,
    mode: str,
    reviewer,
    max_attempts: int = 3,
    proposal_format: str = "diff",
    strategy: str = "single",
    provider_factory=None,
    multi_max_model_calls: int | None = None,
) -> TrialRecord:

    if mode not in (
        "scripted",
        "live",
    ):

        raise ValueError(
            "invalid benchmark mode"
        )

    if proposal_format not in (
        "diff",
        "structured",
    ):

        raise ValueError(
            "invalid proposal format"
        )

    if strategy not in (
        "single",
        "multi",
    ):

        raise ValueError(
            "invalid benchmark strategy"
        )

    if (
        mode == "scripted"
        and provider_factory is not None
    ):

        raise ValueError(
            "scripted mode must not use a live provider"
        )

    if strategy == "multi":

        if proposal_format != "structured":

            raise ValueError(
                "multi-agent requires structured proposals"
            )

        if (
            mode == "live"
            and provider_factory is None
        ):

            raise ValueError(
                "multi-agent live mode requires a direct provider"
            )

    if multi_max_model_calls is not None:

        if (
            strategy != "multi"
            or type(multi_max_model_calls) is not int
            or multi_max_model_calls <= 0
        ):

            raise ValueError(
                "invalid multi-agent model call limit"
            )

    backend = (
        "reference"
        if mode == "scripted"
        else (
            "direct"
            if provider_factory is not None
            else "cli"
        )
    )

    model_call_limit = (
        (
            multi_max_model_calls
            if multi_max_model_calls is not None
            else max_attempts * 3 + 1
        )
        if strategy == "multi"
        else max_attempts
    )

    multi_result = None
    role_usage_json = None

    started = monotonic()

    ledger = UsageLedger()

    repair = None
    holdout = None

    public_verified = False
    approval_seconds = 0.0

    def timed_reviewer(plan):

        nonlocal approval_seconds

        requested = monotonic()

        try:
            return reviewer(plan)

        finally:

            approval_seconds += (
                monotonic() - requested
            )

    def finish(
        status,
        diagnostic="",
        *,
        verified=False,
        holdout_status=None,
    ):

        return TrialRecord(
            task_id=task.task_id,
            trial=trial,
            mode=mode,
            proposal_format=proposal_format,
            status=status,

            repair_status=(
                repair.status.value
                if repair is not None
                else None
            ),

            holdout_status=(
                holdout_status
                if holdout_status is not None
                else (
                    holdout.status.value
                    if holdout is not None
                    else None
                )
            ),

            public_verified=public_verified,
            verified=verified,

            model_attempts=(
                repair.model_attempts
                if repair is not None
                else 0
            ),

            applied_patches=(
                repair.applied_patches
                if repair is not None
                else 0
            ),

            api_call_attempts=ledger.attempted,
            api_usage_complete=ledger.complete,

            known_api_total_tokens=(
                ledger.known_total
            ),

            actual_api_total_tokens=(
                ledger.actual_total
            ),

            elapsed_seconds=round(
                monotonic() - started,
                6,
            ),

            model_seconds=(
                round(
                    ledger.model_seconds,
                    6,
                )
                if mode == "live"
                else None
            ),

            approval_seconds=round(
                approval_seconds,
                6,
            ),

            baseline_cases=(
                len(repair.baseline.cases)
                if repair is not None
                and repair.baseline is not None
                else None
            ),

            candidate_cases=(
                len(repair.latest.cases)
                if repair is not None
                and repair.latest is not None
                else None
            ),

            holdout_cases=(
                len(holdout.cases)
                if holdout is not None
                else None
            ),

            diagnostic=diagnostic,
            strategy=strategy,
            provider_backend=backend,
            model_call_limit=model_call_limit,
            review_rejections=(
                multi_result.review_rejections
                if multi_result is not None
                else None
            ),
            budget_denials=(
                multi_result.budget_denials
                if multi_result is not None
                else None
            ),
            tester_status=(
                multi_result.tester_status
                if multi_result is not None
                else None
            ),
            role_usage_json=role_usage_json,
        )

    try:

        with TemporaryDirectory(
            prefix="devagent-benchmark-",
        ) as directory:

            root = Path(directory)

            public_root = root / "public"

            public_root.mkdir()

            (
                public_root / "solution.py"
            ).write_text(
                task.buggy_source,
                encoding="utf-8",
            )

            (
                public_root / "test_public.py"
            ).write_text(
                task.public_tests,
                encoding="utf-8",
            )

            gate = ApprovalGate(
                public_root,
                CodingMode.REPAIR,
                uuid4(),
            )

            actions = BenchmarkActions(
                gate
            )

            if strategy == "multi":

                from devagent.orchestration.benchmark import (
                    BenchmarkDirectProvider,
                    ReferenceMultiRoleProvider,
                )

                from devagent.orchestration.coding_workflow import (
                    run_multi_agent_repair,
                )

                if mode == "scripted":

                    provider = ReferenceMultiRoleProvider(
                        task
                    )

                else:

                    provider = BenchmarkDirectProvider(
                        provider_factory(),
                        ledger,
                    )

                multi_result = run_multi_agent_repair(
                    actions=actions,
                    provider=provider,
                    human_reviewer=timed_reviewer,
                    task=task.description,
                    editable_files=(
                        "solution.py",
                    ),
                    max_attempts=max_attempts,
                    max_model_calls=model_call_limit,
                )

                repair = multi_result.repair

                role_usage_json = json.dumps(
                    multi_result.usage,
                    ensure_ascii=False,
                    allow_nan=False,
                    sort_keys=True,
                )

            else:

                if mode == "scripted":

                    proposer = (
                        ReferenceProposer(task)
                        if proposal_format == "diff"
                        else StructuredModelPatchProposer(
                            ReferenceSourceProvider(task)
                        )
                    )

                else:

                    proposer_type = (
                        ModelPatchProposer
                        if proposal_format == "diff"
                        else StructuredModelPatchProposer
                    )

                    if provider_factory is None:

                        provider = BenchmarkCliProvider(
                            public_root,
                            ledger,
                        )

                    else:

                        from devagent.orchestration.benchmark import (
                            BenchmarkDirectProvider,
                        )

                        provider = BenchmarkDirectProvider(
                            provider_factory(),
                            ledger,
                        )

                    proposer = proposer_type(
                        provider
                    )

                loop = RepairLoop(
                    actions,
                    proposer,
                    timed_reviewer,
                    editable_files=(
                        "solution.py",
                    ),
                    max_attempts=max_attempts,
                )

                repair = loop.run(
                    task.description
                )

            snapshot = source_snapshot(
                public_root
            )

            # verify public test bytes independently
            if snapshot.get(
                "test_public.py"
            ) != task.public_tests.encode(
                "utf-8"
            ):

                return finish(
                    "test_source_changed",
                    "public test source changed",
                )

            if not repair.repair_verified:

                return finish(
                    repair.status.value,
                    repair.reason,
                )

            expected_public = expected_nodeids(
                "test_public.py",
                task.public_tests,
            )

            if (
                not matches_test_set(
                    repair.baseline,
                    expected_public,
                )
                or not matches_test_set(
                    repair.latest,
                    expected_public,
                )
            ):

                return finish(
                    "test_set_changed",
                    "unexpected public test ids",
                )

            public_verified = True

            # holdout tests are created only after public verification
            holdout_root = root / "holdout"

            holdout_root.mkdir()

            candidate = snapshot[
                "solution.py"
            ]

            (
                holdout_root / "solution.py"
            ).write_bytes(
                candidate
            )

            (
                holdout_root / "test_holdout.py"
            ).write_text(
                task.holdout_tests,
                encoding="utf-8",
            )

            holdout_gate = ApprovalGate(
                holdout_root,
                CodingMode.REPAIR,
                uuid4(),
            )

            holdout_actions = ApprovedCodingActions(
                holdout_gate
            )

            holdout_before = source_snapshot(
                holdout_root
            )

            plan = (
                holdout_actions.prepare_tests()
            )

            if timed_reviewer(plan) is not True:

                holdout_gate.deny(
                    plan.request.request_id
                )

                return finish(
                    "holdout_denied",
                    holdout_status="denied",
                )

            holdout_gate.approve(
                plan.request.request_id,
                confirmation=(
                    plan.request.confirmation
                ),
            )

            holdout = holdout_actions.run_tests(
                plan
            )

            if (
                source_snapshot(
                    holdout_root
                )
                != holdout_before
            ):

                return finish(
                    "workspace_changed",
                    "holdout workspace changed",
                )

            expected_holdout = expected_nodeids(
                "test_holdout.py",
                task.holdout_tests,
            )

            if not matches_test_set(
                holdout,
                expected_holdout,
            ):

                return finish(
                    "holdout_test_set_changed",
                    "unexpected holdout test ids",
                )

            if (
                repair.baseline.sandbox is None
                or holdout.sandbox is None
                or repair.baseline.sandbox.image_id
                != holdout.sandbox.image_id
            ):

                return finish(
                    "holdout_image_changed",
                    "sandbox image changed",
                )

            if (
                not holdout.success
                or any(
                    case.outcome.value != "passed"
                    for case in holdout.cases
                )
            ):

                return finish(
                    "holdout_failed",
                    "independent verification failed",
                )

            return finish(
                "verified",
                verified=True,
            )

    except Exception as error:

        return finish(
            "harness_error",
            type(error).__name__,
        )


def summarize(
    records: list[TrialRecord],
) -> dict:

    modes = {record.mode for record in records}
    formats = {record.proposal_format for record in records}
    if len(modes) > 1 or len(formats) > 1:
        raise ValueError("cannot combine benchmark modes or proposal formats")

    total = len(records)

    verified = sum(
        record.verified
        for record in records
    )

    public_verified = sum(
        record.public_verified
        for record in records
    )

    regressions = sum(
        record.repair_status == "regression"
        for record in records
    )

    api_attempts = sum(
        record.api_call_attempts
        for record in records
    )

    complete_usage = sum(
        record.api_usage_complete
        for record in records
    )

    known_tokens = [
        record.known_api_total_tokens
        for record in records
        if record.known_api_total_tokens
        is not None
    ]

    known_total = (
        sum(known_tokens)
        if known_tokens
        else None
    )

    actual_total = (
        known_total
        if api_attempts > 0
        and api_attempts == complete_usage
        else None
    )

    return {
        "mode": next(iter(modes), None),
        "proposal_format": next(iter(formats), None),
        "total_runs": total,

        "verified_runs": verified,

        "verified_repair_rate": (
            verified / total
            if total
            else None
        ),

        "public_verified_runs": public_verified,

        "public_repair_rate": (
            public_verified / total
            if total
            else None
        ),

        "regression_runs": regressions,

        "detected_regression_rate": (
            regressions / total
            if total
            else None
        ),

        "status_counts": dict(
            Counter(
                record.status
                for record in records
            )
        ),

        "total_model_attempts": sum(
            record.model_attempts
            for record in records
        ),

        "mean_model_attempts": (
            mean(
                record.model_attempts
                for record in records
            )
            if total
            else None
        ),

        "total_applied_patches": sum(
            record.applied_patches
            for record in records
        ),

        "mean_elapsed_seconds": (
            mean(
                record.elapsed_seconds
                for record in records
            )
            if total
            else None
        ),

        "median_elapsed_seconds": (
            median(
                record.elapsed_seconds
                for record in records
            )
            if total
            else None
        ),

        "mean_approval_seconds": (
            mean(
                record.approval_seconds
                for record in records
            )
            if total
            else None
        ),

        "api_call_attempts": api_attempts,

        "api_usage_complete": complete_usage,

        "known_api_total_tokens": known_total,

        "actual_api_total_tokens": actual_total,
    }
