"""Thread-safe shared model call budget."""

from threading import Lock


class ModelCallBudgetExceeded(RuntimeError):
    """The shared model call budget is exhausted."""


class ModelCallBudget:
    """Reserve model calls before provider execution."""

    def __init__(self, max_model_calls: int):

        if (
            type(max_model_calls) is not int
            or max_model_calls <= 0
        ):
            raise ValueError(
                "max_model_calls must be a positive integer"
            )

        self._limit = max_model_calls
        self._attempted = 0
        self._denied = 0
        self._lock = Lock()

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def attempted(self) -> int:

        with self._lock:
            return self._attempted

    @property
    def remaining(self) -> int:

        with self._lock:
            return self._limit - self._attempted

    @property
    def denied(self) -> int:

        with self._lock:
            return self._denied

    def reserve(self) -> int:

        with self._lock:

            if self._attempted >= self._limit:

                self._denied += 1

                raise ModelCallBudgetExceeded(
                    "global model call budget exhausted"
                )

            self._attempted += 1

            return self._attempted

    def summary(self) -> dict[str, int]:

        with self._lock:

            return {
                "max_model_calls": self._limit,
                "attempted_model_calls": self._attempted,
                "remaining_model_calls": (
                    self._limit - self._attempted
                ),
            }