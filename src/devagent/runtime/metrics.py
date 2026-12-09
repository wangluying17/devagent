from dataclasses import dataclass


@dataclass(frozen=True)
class TokenUsage:

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    @classmethod
    def from_response(
        cls,
        response,
    ) -> "TokenUsage | None":

        usage = getattr(
            response,
            "usage",
            None,
        )

        if usage is None:
            return None

        values = [
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
            getattr(usage, "total_tokens", None),
        ]

        # do not fabricate missing usage measurements
        if any(
            type(value) is not int
            or value < 0
            for value in values
        ):

            return None

        return cls(*values)


@dataclass(frozen=True)
class RoundMetrics:

    round_number: int
    estimated_raw_tokens: int
    estimated_input_tokens: int
    compacted_results: int
    usage: TokenUsage | None = None

    @property
    def estimated_saved_tokens(self) -> int:

        return (
            self.estimated_raw_tokens
            - self.estimated_input_tokens
        )
