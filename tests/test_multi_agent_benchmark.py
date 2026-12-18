from dataclasses import replace
from types import SimpleNamespace

import os

import pytest

from devagent.coding.benchmark import (
    ApiUsage,
    BENCHMARK_TASKS,
    TrialRecord,
    UsageLedger,
    evaluate_trial,
)

from devagent.coding.proposer import (
    ProposalRequest,
)

from devagent.orchestration import (
    ModelCallBudget,
    ModelCallBudgetExceeded,
    MultiAgentPatchProposer,
    RoleMeter,
)

from devagent.orchestration.benchmark import (
    BenchmarkDirectProvider,
    ReferenceMultiRoleProvider,
    normalize_usage,
    paired_schedule,
    summarize_comparison,
)


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {"prompt_tokens": 10},
        {
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "total_tokens": 99,
        },
        {
            "prompt_tokens": True,
            "completion_tokens": 2,
            "total_tokens": 3,
        },
        {
            "prompt_tokens": -1,
            "completion_tokens": 2,
            "total_tokens": 1,
        },
    ],
)
def test_invalid_usage_is_unknown(usage):

    assert normalize_usage(usage) is None


def test_usage_normalization():

    usage = normalize_usage(
        SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
        )
    )

    assert usage == ApiUsage(
        prompt=100,
        completion=20,
        total=120,
    )


def test_budget_denial_is_separate():

    budget = ModelCallBudget(1)

    budget.reserve()

    assert budget.remaining == 0
    assert budget.denied == 0

    with pytest.raises(
        ModelCallBudgetExceeded
    ):

        budget.reserve()

    assert budget.attempted == 1
    assert budget.denied == 1


class FakeProvider:

    def __init__(self):

        self.last_usage = None

        self.calls = 0

    def complete(
        self,
        messages,
        tools=None,
        tool_choice=None,
    ):

        self.calls += 1

        if self.calls == 1:

            self.last_usage = SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=2,
                total_tokens=12,
            )

        return {
            "role": "assistant",
            "content": "synthetic response",
        }


def test_direct_provider_preserves_messages():

    class RecordingProvider(FakeProvider):

        def complete(
            self,
            messages,
            tools=None,
            tool_choice=None,
        ):

            assert messages == [
                {
                    "role": "system",
                    "content": "system instruction",
                },
                {
                    "role": "user",
                    "content": "user request",
                },
            ]

            assert tools is None
            assert tool_choice is None

            return super().complete(
                messages,
                tools=tools,
                tool_choice=tool_choice,
            )

    ledger = UsageLedger()

    provider = BenchmarkDirectProvider(
        RecordingProvider(),
        ledger,
    )

    provider.complete(
        [
            {
                "role": "system",
                "content": "system instruction",
            },
            {
                "role": "user",
                "content": "user request",
            },
        ]
    )

    assert ledger.attempted == 1
    assert ledger.complete == 1
    assert ledger.actual_total == 12


def test_stale_usage_is_not_counted_twice():

    ledger = UsageLedger()

    provider = BenchmarkDirectProvider(
        FakeProvider(),
        ledger,
    )

    messages = [
        {
            "role": "user",
            "content": "review",
        }
    ]

    provider.complete(messages)
    provider.complete(messages)

    assert ledger.attempted == 2
    assert ledger.complete == 1
    assert ledger.known_total == 12
    assert ledger.actual_total is None
    assert provider.last_usage is None


def test_failed_request_keeps_unknown_usage():

    class FailedProvider:

        last_usage = None

        def complete(self, *args, **kwargs):

            raise RuntimeError(
                "synthetic provider failure"
            )

    ledger = UsageLedger()

    provider = BenchmarkDirectProvider(
        FailedProvider(),
        ledger,
    )

    with pytest.raises(RuntimeError):

        provider.complete(
            [
                {
                    "role": "user",
                    "content": "review",
                }
            ]
        )

    assert ledger.attempted == 1
    assert ledger.complete == 0
    assert ledger.actual_total is None


def test_direct_provider_rejects_tools():

    ledger = UsageLedger()

    underlying = FakeProvider()

    provider = BenchmarkDirectProvider(
        underlying,
        ledger,
    )

    with pytest.raises(RuntimeError):

        provider.complete(
            [],
            tools=[],
        )

    assert underlying.calls == 0
    assert ledger.attempted == 0


def test_paired_schedule_alternates():

    task = BENCHMARK_TASKS[0]

    schedule = list(
        paired_schedule(
            [task],
            trials=2,
        )
    )

    assert [
        (trial, strategy)
        for _, trial, strategy in schedule
    ] == [
        (1, "single"),
        (1, "multi"),
        (2, "multi"),
        (2, "single"),
    ]


def make_record(
    strategy,
    *,
    trial=1,
    verified=True,
    tokens=100,
    calls=1,
):

    return TrialRecord(
        task_id="addition",
        trial=trial,
        mode="live",

        status=(
            "verified"
            if verified
            else "holdout_failed"
        ),

        repair_status="verified",
        holdout_status=(
            "passed"
            if verified
            else "failed"
        ),

        public_verified=True,
        verified=verified,

        model_attempts=1,
        applied_patches=1,

        api_call_attempts=calls,

        api_usage_complete=(
            calls
            if tokens is not None
            else 0
        ),

        known_api_total_tokens=tokens,

        actual_api_total_tokens=tokens,

        elapsed_seconds=2.0,

        model_seconds=1.0,

        approval_seconds=0.5,

        baseline_cases=2,

        candidate_cases=2,

        holdout_cases=4,

        diagnostic="",

        proposal_format="structured",

        strategy=strategy,

        provider_backend="direct",
    )


def test_comparison_summary():

    records = [
        make_record(
            "single",
            verified=False,
            tokens=100,
            calls=1,
        ),

        make_record(
            "multi",
            verified=True,
            tokens=400,
            calls=4,
        ),
    ]

    result = summarize_comparison(
        records
    )

    paired = result["paired"]

    assert paired["matched_pairs"] == 1

    assert paired["multi_only_verified"] == 1

    assert paired["verified_rate_delta"] == 1.0

    assert paired["complete_token_pairs"] == 1

    assert (
        paired["multi_to_single_token_ratio"]
        == 4.0
    )

    assert paired["mean_model_call_delta"] == 3

    assert (
        result["multi"]["tokens_per_verified_repair"]
        == 400
    )


def test_incomplete_pair_is_not_compared():

    records = [
        make_record(
            "single",
            trial=1,
        ),

        make_record(
            "multi",
            trial=1,
        ),

        make_record(
            "multi",
            trial=2,
        ),
    ]

    result = summarize_comparison(
        records
    )

    assert (
        result["paired"]["matched_pairs"]
        == 1
    )

    assert (
        result["paired"]["multi_only_records"]
        == 1
    )


def test_unknown_usage_excluded_from_token_pair():

    records = [
        make_record(
            "single",
            tokens=100,
        ),

        make_record(
            "multi",
            tokens=None,
        ),
    ]

    result = summarize_comparison(
        records
    )

    assert (
        result["paired"]["complete_token_pairs"]
        == 0
    )

    assert (
        result["paired"]["multi_to_single_token_ratio"]
        is None
    )


def test_duplicate_record_rejected():

    record = make_record("single")

    with pytest.raises(ValueError):

        summarize_comparison(
            [record, record]
        )


def test_mixed_provider_backend_rejected():

    first = make_record("single")

    second = replace(
        make_record("multi"),
        provider_backend="cli",
    )

    with pytest.raises(ValueError):

        summarize_comparison(
            [first, second]
        )


def test_reference_multi_agent_proposal():

    task = BENCHMARK_TASKS[0]

    provider = ReferenceMultiRoleProvider(
        task
    )

    budget = ModelCallBudget(3)

    meter = RoleMeter(
        provider,
        budget=budget,
    )

    proposer = MultiAgentPatchProposer(
        provider,
        meter=meter,
    )

    proposal = proposer.propose(
        ProposalRequest(
            task=task.description,
            attempt=1,
            max_attempts=1,
            sources=(
                (
                    "solution.py",
                    task.buggy_source,
                ),
            ),
            feedback={},
        )
    )

    assert proposal.startswith(
        "--- a/solution.py"
    )

    assert budget.attempted == 3
    assert budget.denied == 0

    assert proposer.review_rejections == 0


def test_scripted_rejects_live_provider():

    with pytest.raises(ValueError):

        evaluate_trial(
            BENCHMARK_TASKS[0],
            trial=1,
            mode="scripted",
            reviewer=lambda plan: True,
            strategy="multi",
            proposal_format="structured",
            provider_factory=lambda: None,
        )


@pytest.mark.skipif(
    os.environ.get(
        "DEVAGENT_DOCKER_INTEGRATION"
    ) != "1",
    reason="requires local docker integration",
)
@pytest.mark.parametrize(
    "strategy",
    ["single", "multi"],
)
def test_scripted_holdout_integration(strategy):

    record = evaluate_trial(
        BENCHMARK_TASKS[0],
        trial=1,
        mode="scripted",
        proposal_format="structured",
        strategy=strategy,
        reviewer=lambda plan: True,
        max_attempts=1,
    )

    assert record.status == "verified"

    assert record.public_verified

    assert record.verified

    assert record.api_call_attempts == 0

    assert record.actual_api_total_tokens is None

    if strategy == "multi":

        assert record.tester_status == "completed"

        assert record.budget_denials == 0

        assert record.role_usage_json is not None