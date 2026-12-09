import json
import math

from typing import Protocol


class TokenCounter(Protocol):

    def count(self, text: str) -> int:
        ...


class Utf8TokenEstimator:

    def count(self, text: str) -> int:

        # estimate tokens from utf-8 byte length
        byte_count = len(
            text.encode("utf-8")
        )

        # use a deliberately cautious approximation
        return math.ceil(byte_count / 2)


def count_request_tokens(
    messages: list[dict],
    tools: list[dict],
    counter: TokenCounter,
) -> int:

    # serialize the complete request input
    payload = json.dumps(
        {
            "messages": messages,
            "tools": tools,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    # reserve estimated message and protocol overhead
    overhead = (
        32
        + 8 * len(messages)
        + 8 * len(tools)
    )

    return counter.count(payload) + overhead
