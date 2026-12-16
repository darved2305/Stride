import itertools

import numpy as np
import pytest

from stride import _native
from stride.engine import Engine
from stride.runtime import open_backend
from stride.sampling import SamplingSettings
from stride.scheduler import QueueFullError, Scheduler, Sequence, TenantQueueFullError
from stride.settings import RuntimeSettings, ServingSettings
from stride.tenants import RateLimitError, Tenant, TokenBudget
from stride.text import TextStream

PAGE = 8


class LetterCodec:
    mapped_tokens = 64

    def token_bytes(self, token):
        return bytes([48 + token])


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def make_scheduler(toy_spec, **changes):
    values = {"most_active": 2, "rows_per_step": 20, "prompt_rows_per_request": 8}
    values |= {"capacity_pages": 16, "tokens_per_page": PAGE, "prefix_sharing": False}
    settings = ServingSettings(**values | changes)
    storage = _native.PagedStorage(toy_spec, settings.capacity_pages, settings.tokens_per_page)
    return Scheduler(storage, settings)


def add(scheduler, tenant, prompt=8, new=8):
    sequence = Sequence([1] * prompt, new, SamplingSettings(), None, tenant)
    scheduler.submit(sequence)
    return sequence


def step(scheduler):
    finished = []
    for chunk in scheduler.plan():
        sequence = chunk.sequence
        ends = chunk.reaches_the_end
        scheduler.charge(chunk)
        sequence.fed_tokens += chunk.tokens
        if ends:
            sequence.history.append(0)
            if sequence.generated_tokens == sequence.max_new_tokens:
                scheduler.remove(sequence)
                finished.append(sequence)
    return finished


def jain(values):
    values = np.asarray(values, dtype=float)
    return values.sum() ** 2 / (len(values) * (values**2).sum())


@pytest.mark.parametrize("weights", [(1, 1), (1, 2), (1, 2, 5), (0.5, 4)])
@pytest.mark.parametrize("shapes", ["equal", "mixed"])
def test_busy_tenants_are_served_by_weight(toy_spec, weights, shapes):
    scheduler = make_scheduler(
        toy_spec, most_active=4, most_waiting=40, most_open_per_tenant=8, decode_row_cost=3.0
    )
    tenants = [Tenant(f"t{index}", weight) for index, weight in enumerate(weights)]
    generator = np.random.default_rng(0)
    work = dict.fromkeys(tenants, 0.0)
    for count in range(6000):
        for index, tenant in enumerate(tenants):
            while sum(s.tenant is tenant for s in (*scheduler.active, *scheduler.waiting)) < 5:
                prompt, new = (8, 8) if shapes == "equal" else [(30, 2), (4, 20), (12, 9)][index]
                add(scheduler, tenant, prompt, int(generator.integers(1, new + 1)))
        before = {s: (s.fed_tokens, s.generated_tokens) for s in scheduler.active}
        present = [*scheduler.active, *scheduler.waiting]
        step(scheduler)
        for sequence in present if count >= 1000 else ():
            fed, generated = before.get(sequence, (0, 0))
            rows = sequence.fed_tokens - fed
            work[sequence.tenant] += 3 * rows if generated else rows
    assert jain([work[tenant] / tenant.weight for tenant in tenants]) >= 0.99


def test_prompt_rows_go_to_the_least_served_tenant_first(toy_spec):
    scheduler = make_scheduler(toy_spec, rows_per_step=8)
    first, second = add(scheduler, Tenant("a"), 30), add(scheduler, Tenant("b"), 30)
    for _ in range(6):
        step(scheduler)
    assert (first.fed_tokens, second.fed_tokens) == (24, 24)


def test_a_request_passed_too_often_goes_first(toy_spec):
    scheduler = make_scheduler(toy_spec, most_passes=2, most_active=1)
    add(scheduler, Tenant("running"))
    step(scheduler)
    passed, other = add(scheduler, Tenant("passed")), add(scheduler, Tenant("other"))
    scheduler.served["passed"] = scheduler.served["other"] + 100
    assert scheduler.next_in_line() == [other, passed]
    passed.times_passed = 2
    assert scheduler.next_in_line() == [passed, other]


def test_service_is_forgotten_when_everyone_has_left(toy_spec, toy_weights):
    engine = make_engine(toy_spec, toy_weights, Clock())
    _, outputs = submit(engine, Tenant("a", weight=2), 10, 5)
    finish(engine)
    decoded = outputs[-1].generated_tokens - 1
    assert engine._scheduler.served == {"a": (10 + 10 * decoded) / 2}
    submit(engine, Tenant("b"))
    assert engine._scheduler.served == {"b": 0.0}


def test_a_newcomer_goes_ahead_of_a_long_queue(toy_spec):
    scheduler = make_scheduler(toy_spec, most_active=1, most_open_per_tenant=20)
    for _ in range(10):
        add(scheduler, Tenant("busy"))
    for _ in range(3):
        step(scheduler)
    newcomer = add(scheduler, Tenant("new"))
    finished = []
    while newcomer not in finished:
        finished += step(scheduler)
    assert len(finished) <= 3


def test_waiting_without_work_earns_no_credit(toy_spec):
    scheduler = make_scheduler(toy_spec, most_active=1, most_open_per_tenant=20)
    busy, late = Tenant("busy"), Tenant("late")
    for _ in range(15):
        add(scheduler, busy)
    finished = []
    while len(finished) < 8:
        finished += step(scheduler)
    for _ in range(6):
        add(scheduler, late)
    finished.clear()
    while len(finished) < 8:
        finished += step(scheduler)
    assert 3 <= sum(sequence.tenant is late for sequence in finished) <= 5


def test_leaving_and_returning_does_not_reset_service(toy_spec):
    scheduler = make_scheduler(toy_spec)
    add(scheduler, Tenant("steady", weight=1000), 8, 50)
    greedy = add(scheduler, Tenant("greedy"), 50, 1)
    while greedy not in step(scheduler):
        pass
    add(scheduler, Tenant("greedy"))
    add(scheduler, Tenant("new"))
    assert scheduler.served["greedy"] == 50
    assert scheduler.served["new"] == scheduler.served["steady"] < 1


def test_one_tenant_keeps_arrival_order(toy_spec):
    scheduler = make_scheduler(toy_spec, most_open_per_tenant=20)
    sequences = [add(scheduler, Tenant("a"), 8, 1 + index % 3) for index in range(12)]
    admitted = []
    while scheduler.waiting or scheduler.active:
        step(scheduler)
        admitted += [s for s in sequences if s.fed_tokens and s not in admitted]
    assert admitted == sequences


def test_a_large_request_is_passed_at_most_a_fixed_number_of_times(toy_spec):
    scheduler = make_scheduler(toy_spec, most_passes=3, capacity_pages=8)
    small, large = Tenant("small", weight=1000), Tenant("large")
    lengths = itertools.cycle((25, 13, 20))
    for _ in range(2):
        add(scheduler, small, 8, next(lengths))
    step(scheduler)
    waiting = add(scheduler, large, 50, 10)
    scheduler.served["small"] = scheduler.served["large"] + 1
    for _ in range(500):
        while sum(s.tenant is small for s in (*scheduler.active, *scheduler.waiting)) < 4:
            add(scheduler, small, 8, next(lengths))
        step(scheduler)
        if waiting.cache is not None:
            break
    assert waiting.cache is not None
    assert waiting.times_passed == 3


def test_one_tenant_leaves_room_for_the_next(toy_spec):
    scheduler = make_scheduler(toy_spec, most_active=4, most_active_per_tenant=3)
    flood = [add(scheduler, Tenant("flood")) for _ in range(6)]
    step(scheduler)
    assert scheduler.active == flood[:3]
    newcomer = add(scheduler, Tenant("new"))
    step(scheduler)
    assert scheduler.active == [*flood[:3], newcomer]


def test_a_server_without_keys_uses_every_slot(toy_spec):
    scheduler = make_scheduler(toy_spec, most_active=4, most_active_per_tenant=1)
    for _ in range(6):
        add(scheduler, Tenant())
    step(scheduler)
    assert len(scheduler.active) == 4


def test_small_requests_use_room_a_large_one_cannot(toy_spec):
    scheduler = make_scheduler(toy_spec, most_active=4, capacity_pages=8)
    add(scheduler, Tenant("first"), 30, 3)
    step(scheduler)
    blocked = add(scheduler, Tenant("large"), 50, 10)
    other = add(scheduler, Tenant("small"), 8, 8)
    step(scheduler)
    assert blocked.cache is None
    assert other.cache is not None
    assert blocked.times_passed == 1


def test_open_requests_are_limited_per_tenant(toy_spec):
    scheduler = make_scheduler(toy_spec, most_waiting=10, most_open_per_tenant=3)
    for _ in range(3):
        add(scheduler, Tenant("a"))
    with pytest.raises(TenantQueueFullError):
        add(scheduler, Tenant("a"))
    for _ in range(5):
        add(scheduler, Tenant("b", most_open=5))
    with pytest.raises(TenantQueueFullError):
        add(scheduler, Tenant("b", most_open=5))
    for _ in range(4):
        add(scheduler, Tenant())
    with pytest.raises(QueueFullError) as full:
        add(scheduler, Tenant("c"))
    assert not isinstance(full.value, TenantQueueFullError)


def test_budget_keeps_what_was_used_when_its_rate_changes():
    budget = TokenBudget(60, 0.0)
    budget.take(50, 0.0)
    budget.change_rate(600, 0.0)
    assert budget.available(0.0) == 10
    assert budget.available(1.0) == 20
    budget.change_rate(6, 1.0)
    assert budget.available(1.0) == 6
    assert budget.available(1000.0) == 6


def test_budget_refills_over_time_up_to_its_size():
    budget = TokenBudget(60, 100.0)
    budget.take(50, 100.0)
    with pytest.raises(RateLimitError) as limited:
        budget.take(20, 100.0)
    assert limited.value.retry_seconds == 10
    budget.take(20, 110.0)
    assert budget.available(110.0) == 0
    assert budget.available(1000.0) == 60
    budget.give_back(40, 1000.0)
    assert budget.available(1000.0) == 60
    with pytest.raises(ValueError, match="allowance"):
        budget.take(61, 1000.0)


def make_engine(toy_spec, toy_weights, clock, **changes):
    values = {"rows_per_step": 12, "capacity_pages": 16, "tokens_per_page": PAGE} | changes
    backend = open_backend("cpu-scalar", toy_spec, toy_weights)
    settings = RuntimeSettings(serving=ServingSettings(**values))
    return Engine(toy_spec, backend, settings, 64, clock)


def submit(engine, tenant, prompt=10, new=10):
    outputs = []
    stream = TextStream(LetterCodec(), ())
    ticket = engine.submit([3] * prompt, new, SamplingSettings(), stream, outputs.append, tenant)
    return ticket, outputs


def finish(engine):
    while engine.step():
        pass


@pytest.mark.parametrize("started", [False, True])
def test_unused_tokens_are_returned(toy_spec, toy_weights, started):
    engine = make_engine(toy_spec, toy_weights, Clock())
    tenant = Tenant("a", tokens_per_minute=100)
    ticket, outputs = submit(engine, tenant, 10, 30)
    budget = engine._budget(tenant, 0.0)
    assert budget.available(0.0) == 60
    if started:
        engine.step()
    engine.cancel(ticket)
    finish(engine)
    used = 10 + outputs[-1].generated_tokens if started else 0
    assert budget.available(0.0) == 100 - used


def test_rejected_requests_cost_nothing(toy_spec, toy_weights):
    engine = make_engine(toy_spec, toy_weights, Clock())
    tenant = Tenant("a", most_open=1, tokens_per_minute=100)
    submit(engine, tenant)
    with pytest.raises(TenantQueueFullError):
        submit(engine, tenant)
    assert engine._budget(tenant, 0.0).available(0.0) == 80
    finish(engine)
    reply = submit(engine, tenant)[1]
    finish(engine)
    assert reply[-1].finish_reason in ("length", "stop")


def test_allowances_are_separate_and_count_reused_prompts(toy_spec, toy_weights):
    clock = Clock()
    engine = make_engine(toy_spec, toy_weights, clock)
    limited, other = Tenant("a", tokens_per_minute=60), Tenant("b", tokens_per_minute=60)
    for _ in range(2):
        _, outputs = submit(engine, limited, 20, 1)
        finish(engine)
    assert outputs[-1].reused_tokens == 16
    with pytest.raises(RateLimitError) as refused:
        submit(engine, limited, 20, 1)
    assert refused.value.retry_seconds == 3
    submit(engine, other, 20, 1)
    clock.now = 3.0
    submit(engine, limited, 20, 1)


@pytest.mark.parametrize(
    "values",
    [{"weight": 0}, {"weight": float("inf")}, {"weight": True}, {"weight": "2"}]
    + [{name: value} for name in ("most_open", "tokens_per_minute") for value in (0, 1.5, True)],
)
def test_invalid_tenant_settings_are_rejected(values):
    with pytest.raises(ValueError, match="positive"):
        Tenant("a", **values)


def test_a_new_rate_applies_to_the_next_request(toy_spec, toy_weights):
    clock = Clock()
    engine = make_engine(toy_spec, toy_weights, clock)
    slow, fast = (Tenant("a", tokens_per_minute=rate) for rate in (20, 600))
    submit(engine, slow)
    finish(engine)
    engine._budgets["a"].take(engine._budgets["a"].available(0.0), 0.0)
    clock.now = 2.0
    with pytest.raises(RateLimitError):
        submit(engine, slow)
    with pytest.raises(RateLimitError):
        submit(engine, fast)
    clock.now = 4.0
    submit(engine, fast)
    finish(engine)
    with pytest.raises(ValueError, match="allowance"):
        submit(engine, slow, 10, 11)
