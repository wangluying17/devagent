from dataclasses import dataclass

from devagent.memory.checkpoint import verify_checkpoint
from devagent.memory.models import Checkpoint, Run
from devagent.memory.recovery import InvalidRecoveryState


@dataclass(frozen=True)
class ModelRoundBudget:
    max_steps: int
    attempted_rounds: int
    completed_rounds: int

    def __post_init__(self):
        # reject invalid counter types
        for value in (
            self.max_steps,
            self.attempted_rounds,
            self.completed_rounds,
        ):
            if type(value) is not int:
                raise InvalidRecoveryState(
                    "model round counters must be integers"
                )

        # validate the original execution budget
        if self.max_steps <= 0:
            raise InvalidRecoveryState(
                "max_steps must be positive"
            )

        if self.attempted_rounds < 0:
            raise InvalidRecoveryState(
                "attempted rounds cannot be negative"
            )

        if self.completed_rounds < 0:
            raise InvalidRecoveryState(
                "completed rounds cannot be negative"
            )

        if self.attempted_rounds > self.max_steps:
            raise InvalidRecoveryState(
                "attempted rounds exceed max_steps"
            )

        if self.completed_rounds > self.attempted_rounds:
            raise InvalidRecoveryState(
                "completed rounds exceed attempted rounds"
            )

    @property
    def remaining_rounds(self) -> int:
        return self.max_steps - self.attempted_rounds

    @property
    def uncompleted_rounds(self) -> int:
        return (
            self.attempted_rounds
            - self.completed_rounds
        )

    @property
    def exhausted(self) -> bool:
        return self.remaining_rounds == 0

    @property
    def next_round_number(self) -> int | None:
        # a candidate round number, not execution permission
        if self.exhausted:
            return None

        return self.attempted_rounds + 1


def recover_model_round_budget(
    *,
    run: Run,
    checkpoint: Checkpoint,
) -> ModelRoundBudget:
    """recover the budget from a matching, verified checkpoint."""

    # verify the checkpoint payload and checksum
    verify_checkpoint(checkpoint)

    if checkpoint.run_id != run.run_id:
        raise InvalidRecoveryState(
            "checkpoint belongs to a different run"
        )

    if checkpoint.run_version != run.version:
        raise InvalidRecoveryState(
            "checkpoint does not match run version"
        )

    if checkpoint.run_status != run.status:
        raise InvalidRecoveryState(
            "checkpoint does not match run status"
        )

    if checkpoint.max_steps != run.max_steps:
        raise InvalidRecoveryState(
            "checkpoint does not match max_steps"
        )

    if (
        checkpoint.attempted_model_rounds
        != run.attempted_model_rounds
    ):
        raise InvalidRecoveryState(
            "checkpoint does not match attempted rounds"
        )

    if (
        checkpoint.completed_model_rounds
        != run.completed_model_rounds
    ):
        raise InvalidRecoveryState(
            "checkpoint does not match completed rounds"
        )

    return ModelRoundBudget(
        max_steps=run.max_steps,
        attempted_rounds=run.attempted_model_rounds,
        completed_rounds=run.completed_model_rounds,
    )