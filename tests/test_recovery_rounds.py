from dataclasses import FrozenInstanceError

import pytest

from devagent.memory.recovery import InvalidRecoveryState
from devagent.memory.recovery_rounds import ModelRoundBudget


@pytest.mark.parametrize(
    (
        "max_steps",
        "attempted",
        "completed",
        "remaining",
        "uncompleted",
        "next_round",
    ),
    [
        (8, 0, 0, 8, 0, 1),
        (8, 3, 3, 5, 0, 4),
        (8, 5, 4, 3, 1, 6),
        (8, 8, 8, 0, 0, None),
        (8, 8, 7, 0, 1, None),
        (1, 1, 0, 0, 1, None),
    ],
)
def test_model_round_budget(
    max_steps,
    attempted,
    completed,
    remaining,
    uncompleted,
    next_round,
):
    budget = ModelRoundBudget(
        max_steps=max_steps,
        attempted_rounds=attempted,
        completed_rounds=completed,
    )

    assert budget.remaining_rounds == remaining
    assert budget.uncompleted_rounds == uncompleted
    assert budget.next_round_number == next_round
    assert budget.exhausted == (remaining == 0)


@pytest.mark.parametrize(
    ("max_steps", "attempted", "completed"),
    [
        (0, 0, 0),
        (-1, 0, 0),
        (8, -1, 0),
        (8, 0, -1),
        (8, 9, 4),
        (8, 3, 4),
        (True, 0, 0),
        (8, True, 0),
        (8, 0, False),
        (8, 1.5, 0),
        ("8", 0, 0),
    ],
)
def test_invalid_model_round_budget(
    max_steps,
    attempted,
    completed,
):
    with pytest.raises(InvalidRecoveryState):
        ModelRoundBudget(
            max_steps=max_steps,
            attempted_rounds=attempted,
            completed_rounds=completed,
        )


def test_model_round_budget_is_immutable():
    budget = ModelRoundBudget(
        max_steps=8,
        attempted_rounds=5,
        completed_rounds=4,
    )

    with pytest.raises(FrozenInstanceError):
        budget.max_steps = 20