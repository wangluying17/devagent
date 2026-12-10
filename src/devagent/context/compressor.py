import hashlib
import json

from copy import deepcopy
from dataclasses import dataclass

from devagent.context.budget import (
    ContextBudgetManager,
    ContextBudgetExceeded,
)


@dataclass(frozen=True)
class CompressionConfig:

    keep_recent_rounds: int = 1
    preview_chars: int = 256

    def __post_init__(self):

        if self.keep_recent_rounds < 1:
            raise ValueError(
                "keep_recent_rounds must be positive"
            )

        if self.preview_chars < 0:
            raise ValueError(
                "preview_chars cannot be negative"
            )


@dataclass(frozen=True)
class CompressionResult:

    messages: list[dict]
    original_tokens: int
    compressed_tokens: int
    compacted_results: int

    @property
    def saved_tokens(self) -> int:

        return (
            self.original_tokens
            - self.compressed_tokens
        )

    @property
    def reduction_rate(self) -> float:

        if self.original_tokens == 0:
            return 0.0

        return (
            self.saved_tokens
            / self.original_tokens
        )


class ContextCompressor:

    def __init__(
        self,
        budget: ContextBudgetManager | None = None,
        config: CompressionConfig | None = None,
    ):

        self.budget = (
            budget
            if budget is not None
            else ContextBudgetManager()
        )

        self.config = (
            config
            if config is not None
            else CompressionConfig()
        )

    @staticmethod
    def _tool_rounds(
        messages: list[dict],
    ) -> list[list[int]]:

        # validate the single-task message prefix
        if (
            len(messages) < 2
            or messages[0].get("role") != "system"
            or messages[1].get("role") != "user"
            or not isinstance(
                messages[0].get("content"), str
            )
            or not isinstance(
                messages[1].get("content"), str
            )
        ):

            raise ValueError(
                "Invalid agent history prefix"
            )

        rounds: list[list[int]] = []

        cursor = 2

        # group assistant calls and their tool results
        while cursor < len(messages):

            assistant = messages[cursor]

            calls = assistant.get("tool_calls")

            if (
                assistant.get("role") != "assistant"
                or not isinstance(calls, list)
                or not calls
            ):

                raise ValueError(
                    "Expected assistant tool calls"
                )

            expected_ids: set[str] = set()

            for call in calls:

                if not isinstance(call, dict):
                    raise ValueError(
                        "Invalid tool call"
                    )

                call_id = call.get("id")

                if (
                    not isinstance(call_id, str)
                    or not call_id.strip()
                    or call_id in expected_ids
                ):

                    raise ValueError(
                        "Invalid or duplicate tool call ID"
                    )

                expected_ids.add(call_id)

            cursor += 1

            result_indices = []

            # consume all results in the current round
            for _ in range(len(expected_ids)):

                if cursor >= len(messages):

                    raise ValueError(
                        "Incomplete tool call round"
                    )

                result = messages[cursor]

                call_id = result.get("tool_call_id")

                if (
                    result.get("role") != "tool"
                    or not isinstance(call_id, str)
                    or call_id not in expected_ids
                    or not isinstance(
                        result.get("content"), str
                    )
                ):

                    raise ValueError(
                        "Invalid tool result pairing"
                    )

                expected_ids.remove(call_id)

                result_indices.append(cursor)

                cursor += 1

            rounds.append(result_indices)

        return rounds

    @staticmethod
    def _compact_result(
        content: str,
        preview_chars: int,
    ) -> str:

        raw = content.encode("utf-8")

        record = {
            "compacted": True,
            "notice": (
                "Tool output was compacted. "
                "Some information has been omitted. "
                "Use an authorized tool to verify missing details. "
                "For file reads, request smaller line ranges "
                "instead of reading the entire file again."
            ),
            "original_bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

        # preserve a known result status when available
        try:

            parsed = json.loads(content)

            if (
                isinstance(parsed, dict)
                and isinstance(parsed.get("ok"), bool)
            ):

                record["original_ok"] = parsed["ok"]

        except (ValueError, RecursionError):
            pass

        # retain an exact extract rather than a generated summary
        if preview_chars > 0:

            record["preview"] = content[:preview_chars]

        return json.dumps(
            record,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    def compress(
        self,
        messages: list[dict],
        tools: list[dict],
        *,
        allow_recent: bool = False,
    ) -> CompressionResult:

        # validate complete tool-call rounds
        rounds = self._tool_rounds(messages)

        # preserve the original execution history
        output = deepcopy(messages)

        original_tokens = self.budget.count_input(
            messages,
            tools,
        )

        current_tokens = original_tokens

        compacted: set[int] = set()

        limit = self.budget.config.input_limit

        if current_tokens <= limit:

            return CompressionResult(
                messages=output,
                original_tokens=original_tokens,
                compressed_tokens=current_tokens,
                compacted_results=0,
            )

        # protect the most recent completed rounds
                # separate old and protected tool rounds
        old_rounds = rounds[
            :-self.config.keep_recent_rounds
        ]

        recent_rounds = rounds[
            -self.config.keep_recent_rounds:
        ]

        old_indices = [
            index
            for group in old_rounds
            for index in group
        ]

        recent_indices = [
            index
            for group in recent_rounds
            for index in group
        ]

        preview_options = tuple(dict.fromkeys([
            self.config.preview_chars,
            0,
        ]))

        # compact older results before recent results
        phases = [
            old_indices,
        ]

        if allow_recent:

            phases.append(
                recent_indices
            )

        for eligible in phases:

            for preview_chars in preview_options:

                for index in eligible:

                    if current_tokens <= limit:
                        break

                    original_content = (
                        messages[index]["content"]
                    )

                    replacement = self._compact_result(
                        original_content,
                        preview_chars,
                    )

                    previous_content = (
                        output[index]["content"]
                    )

                    output[index]["content"] = (
                        replacement
                    )

                    estimated = self.budget.count_input(
                        output,
                        tools,
                    )

                    # reject replacements that increase cost
                    if estimated >= current_tokens:

                        output[index]["content"] = (
                            previous_content
                        )

                        continue

                    current_tokens = estimated

                    compacted.add(index)

                if current_tokens <= limit:
                    break

            if current_tokens <= limit:
                break


        # reject requests that remain oversized
        final_tokens = self.budget.validate_input(
            output,
            tools,
        )

        return CompressionResult(
            messages=output,
            original_tokens=original_tokens,
            compressed_tokens=final_tokens,
            compacted_results=len(compacted),
        )
