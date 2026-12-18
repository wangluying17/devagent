from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from devagent.orchestration import (
    AgentRole,
    ModelCallBudget,
    ModelCallBudgetExceeded,
    RoleMeter,
)


@pytest.mark.parametrize(
    "limit",
    [0, -1, True, 1.5, None],
)
def test_invalid_budget(limit):

    with pytest.raises(ValueError):
        ModelCallBudget(limit)


def test_budget_reservation():

    budget = ModelCallBudget(2)

    assert budget.reserve() == 1
    assert budget.reserve() == 2

    assert budget.attempted == 2
    assert budget.remaining == 0

    with pytest.raises(ModelCallBudgetExceeded):
        budget.reserve()

    assert budget.attempted == 2


def test_budget_summary():

    budget = ModelCallBudget(5)

    budget.reserve()
    budget.reserve()

    assert budget.summary() == {
        "max_model_calls": 5,
        "attempted_model_calls": 2,
        "remaining_model_calls": 3,
    }


def test_concurrent_reservations():

    budget = ModelCallBudget(3)

    barrier = Barrier(8, timeout=5)

    def worker():

        barrier.wait()

        try:
            return budget.reserve()

        except ModelCallBudgetExceeded:
            return None

    with ThreadPoolExecutor(
        max_workers=8
    ) as pool:

        results = list(
            pool.map(
                lambda _: worker(),
                range(8),
            )
        )

    accepted = sorted(
        result
        for result in results
        if result is not None
    )

    assert accepted == [1, 2, 3]
    assert results.count(None) == 5
    assert budget.remaining == 0


class FakeProvider:

    def __init__(self, fail=False):

        self.call_count = 0
        self.last_usage = None
        self.fail = fail

    def complete(
        self,
        messages,
        tools=None,
        tool_choice=None,
    ):

        self.call_count += 1

        if self.fail:
            raise RuntimeError("synthetic failure")

        return {
            "role": "assistant",
            "content": "completed",
        }


def test_roles_share_budget():

    provider = FakeProvider()

    budget = ModelCallBudget(2)

    meter = RoleMeter(
        provider,
        budget=budget,
    )

    messages = [
        {
            "role": "user",
            "content": "analyze source",
        }
    ]

    meter.complete(
        AgentRole.PLANNER,
        messages,
    )

    meter.complete(
        AgentRole.CODER,
        messages,
    )

    with pytest.raises(ModelCallBudgetExceeded):

        meter.complete(
            AgentRole.REVIEWER,
            messages,
        )

    assert provider.call_count == 2
    assert budget.attempted == 2
    assert len(meter.calls) == 2


def test_failed_call_consumes_budget():

    provider = FakeProvider(fail=True)

    budget = ModelCallBudget(1)

    meter = RoleMeter(
        provider,
        budget=budget,
    )

    messages = [
        {
            "role": "user",
            "content": "analyze source",
        }
    ]

    with pytest.raises(RuntimeError):

        meter.complete(
            AgentRole.PLANNER,
            messages,
        )

    assert budget.remaining == 0

    with pytest.raises(ModelCallBudgetExceeded):

        meter.complete(
            AgentRole.PLANNER,
            messages,
        )

    assert provider.call_count == 1
    assert len(meter.calls) == 1


def test_independent_meters_share_budget():

    budget = ModelCallBudget(1)

    provider_one = FakeProvider()
    provider_two = FakeProvider()

    first = RoleMeter(
        provider_one,
        budget=budget,
    )

    second = RoleMeter(
        provider_two,
        budget=budget,
    )

    messages = [
        {
            "role": "user",
            "content": "review",
        }
    ]

    first.complete(
        AgentRole.PLANNER,
        messages,
    )

    with pytest.raises(ModelCallBudgetExceeded):

        second.complete(
            AgentRole.REVIEWER,
            messages,
        )

    assert provider_one.call_count == 1
    assert provider_two.call_count == 0