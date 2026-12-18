"""Paired single-agent and multi-agent benchmark utilities."""

from collections.abc import Mapping
from statistics import mean
from time import monotonic

import json

from devagent.coding.benchmark import (
    ApiUsage,
    ReferenceSourceProvider,
    TrialRecord,
    summarize,
)


def read_last_usage(provider):

    try:

        return getattr(
            provider,
            "last_usage",
            None,
        )

    except Exception:

        return None


def normalize_usage(value) -> ApiUsage | None:

    if value is None:
        return None

    def read(long_name, short_name):

        if isinstance(value, Mapping):

            return value.get(
                long_name,
                value.get(short_name),
            )

        return getattr(
            value,
            long_name,
            getattr(value, short_name, None),
        )

    try:

        prompt = read(
            "prompt_tokens",
            "prompt",
        )

        completion = read(
            "completion_tokens",
            "completion",
        )

        total = read(
            "total_tokens",
            "total",
        )

    except Exception:

        return None

    if any(
        type(item) is not int
        or item < 0
        for item in (
            prompt,
            completion,
            total,
        )
    ):

        return None

    if prompt + completion != total:

        return None

    return ApiUsage(
        prompt=prompt,
        completion=completion,
        total=total,
    )


class BenchmarkDirectProvider:
    """Measure direct provider invocations without rewriting prompts."""

    def __init__(self, provider, ledger):

        self.provider = provider
        self.ledger = ledger

        self.last_usage = None

    def complete(
        self,
        messages,
        *,
        tools=None,
        tool_choice=None,
    ):

        if (
            tools is not None
            or tool_choice is not None
        ):

            raise RuntimeError(
                "benchmark tools are not permitted"
            )

        previous = read_last_usage(
            self.provider
        )

        self.last_usage = None

        index = len(
            self.ledger.observations
        )

        # missing usage remains unknown
        self.ledger.observations.append(
            None
        )

        started = monotonic()

        try:

            response = self.provider.complete(
                messages,
                tools=None,
                tool_choice=None,
            )

            current = read_last_usage(
                self.provider
            )

            if (
                current is not None
                and current is not previous
            ):

                usage = normalize_usage(
                    current
                )

                if usage is not None:

                    self.ledger.observations[
                        index
                    ] = usage

                    # preserve the original usage object
                    self.last_usage = current

            return response

        finally:

            self.ledger.model_seconds += (
                monotonic() - started
            )


class ReferenceMultiRoleProvider:
    """Return deterministic synthetic responses for offline tests."""

    def __init__(self, task):

        self.reference_provider = (
            ReferenceSourceProvider(task)
        )

        self.last_usage = None

    def complete(
        self,
        messages,
        *,
        tools=None,
        tool_choice=None,
    ):

        if (
            tools is not None
            or tool_choice is not None
        ):

            raise RuntimeError(
                "tools are not permitted"
            )

        system = "\n".join(
            message["content"]
            for message in messages
            if message.get("role") == "system"
        )

        if (
            "Return a concise repair plan"
            in system
        ):

            content = (
                "Identify the incorrect behavior "
                "and make a minimal source correction."
            )

        elif (
            "Review the exact candidate patch"
            in system
        ):

            content = json.dumps(
                {
                    "decision": "accept",
                    "feedback": (
                        "Synthetic reference candidate "
                        "accepted for real test verification."
                    ),
                }
            )

        elif (
            "Copy the authoritative repair_verified"
            in system
        ):

            user_content = next(
                message["content"]
                for message in reversed(messages)
                if message.get("role") == "user"
            )

            start = user_content.index("{")

            data, _ = (
                json.JSONDecoder().raw_decode(
                    user_content[start:]
                )
            )

            verified = data[
                "repair_verified"
            ]

            if type(verified) is not bool:

                raise RuntimeError(
                    "invalid synthetic tester evidence"
                )

            content = json.dumps(
                {
                    "repair_verified": verified,
                    "summary": (
                        "Synthetic analysis of actual "
                        "sandbox test results."
                    ),
                }
            )

        elif (
            "the complete updated source"
            in system
        ):

            return self.reference_provider.complete(
                messages,
                tools=None,
                tool_choice=None,
            )

        else:

            raise RuntimeError(
                "unknown synthetic role prompt"
            )

        return {
            "role": "assistant",
            "content": content,
        }


def paired_schedule(
    tasks,
    trials: int,
):

    pair_index = 0

    for task in tasks:

        for trial in range(
            1,
            trials + 1,
        ):

            # alternate the arm executed first
            strategies = (
                ("single", "multi")
                if pair_index % 2 == 0
                else ("multi", "single")
            )

            for strategy in strategies:

                yield (
                    task,
                    trial,
                    strategy,
                )

            pair_index += 1


def summarize_arm(
    records: list[TrialRecord],
) -> dict:

    summary = summarize(records)

    verified = summary[
        "verified_runs"
    ]

    total_tokens = summary[
        "actual_api_total_tokens"
    ]

    model_times = [
        record.model_seconds
        for record in records
        if record.model_seconds is not None
    ]

    summary.update(
        {
            "mean_model_seconds": (
                mean(model_times)
                if model_times
                else None
            ),

            "tokens_per_verified_repair": (
                total_tokens / verified
                if total_tokens is not None
                and verified > 0
                else None
            ),

            "review_rejections": sum(
                record.review_rejections
                for record in records
                if record.review_rejections is not None
            ),

            "budget_denials": sum(
                record.budget_denials
                for record in records
                if record.budget_denials is not None
            ),

            "review_telemetry_runs": sum(
                record.review_rejections is not None
                for record in records
            ),

            "budget_telemetry_runs": sum(
                record.budget_denials is not None
                for record in records
            ),
        }
    )

    return summary


def summarize_comparison(
    records: list[TrialRecord],
) -> dict:

    modes = {
        record.mode
        for record in records
    }

    formats = {
        record.proposal_format
        for record in records
    }

    backends = {
        record.provider_backend
        for record in records
    }

    if (
        len(modes) > 1
        or len(formats) > 1
        or len(backends) > 1
    ):

        raise ValueError(
            "incompatible comparison settings"
        )

    groups = {
        "single": {},
        "multi": {},
    }

    for record in records:

        if record.strategy not in groups:

            raise ValueError(
                "unknown benchmark strategy"
            )

        key = (
            record.task_id,
            record.trial,
        )

        group = groups[
            record.strategy
        ]

        if key in group:

            raise ValueError(
                "duplicate benchmark record"
            )

        group[key] = record

    single = groups["single"]
    multi = groups["multi"]

    paired_keys = sorted(
        single.keys() & multi.keys()
    )

    paired_single = [
        single[key]
        for key in paired_keys
    ]

    paired_multi = [
        multi[key]
        for key in paired_keys
    ]

    outcomes = {
        "both_verified": 0,
        "single_only_verified": 0,
        "multi_only_verified": 0,
        "neither_verified": 0,
    }

    token_pairs = []

    for key in paired_keys:

        left = single[key]
        right = multi[key]

        if left.verified and right.verified:

            outcomes["both_verified"] += 1

        elif left.verified:

            outcomes["single_only_verified"] += 1

        elif right.verified:

            outcomes["multi_only_verified"] += 1

        else:

            outcomes["neither_verified"] += 1

        if (
            left.actual_api_total_tokens
            is not None
            and right.actual_api_total_tokens
            is not None
        ):

            token_pairs.append(
                (
                    left.actual_api_total_tokens,
                    right.actual_api_total_tokens,
                )
            )

    matched = len(paired_keys)

    single_rate = (
        sum(
            record.verified
            for record in paired_single
        ) / matched
        if matched
        else None
    )

    multi_rate = (
        sum(
            record.verified
            for record in paired_multi
        ) / matched
        if matched
        else None
    )

    single_tokens = (
        sum(left for left, _ in token_pairs)
        if token_pairs
        else None
    )

    multi_tokens = (
        sum(right for _, right in token_pairs)
        if token_pairs
        else None
    )

    return {
        "mode": next(iter(modes), None),

        "proposal_format": (
            next(iter(formats), None)
        ),

        "provider_backend": (
            next(iter(backends), None)
        ),

        "single": summarize_arm(
            list(single.values())
        ),

        "multi": summarize_arm(
            list(multi.values())
        ),

        "paired": {
            "matched_pairs": matched,

            "single_only_records": len(
                single.keys() - multi.keys()
            ),

            "multi_only_records": len(
                multi.keys() - single.keys()
            ),

            "single_verified_rate": (
                single_rate
            ),

            "multi_verified_rate": (
                multi_rate
            ),

            "verified_rate_delta": (
                multi_rate - single_rate
                if matched
                else None
            ),

            **outcomes,

            "mean_model_call_delta": (
                mean(
                    multi[key].api_call_attempts
                    - single[key].api_call_attempts
                    for key in paired_keys
                )
                if matched
                else None
            ),

            "mean_elapsed_delta_seconds": (
                mean(
                    multi[key].elapsed_seconds
                    - single[key].elapsed_seconds
                    for key in paired_keys
                )
                if matched
                else None
            ),

            "complete_token_pairs": (
                len(token_pairs)
            ),

            "single_tokens": single_tokens,

            "multi_tokens": multi_tokens,

            "multi_to_single_token_ratio": (
                multi_tokens / single_tokens
                if single_tokens is not None
                and single_tokens > 0
                else None
            ),
        },
    }