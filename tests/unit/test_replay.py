import itertools
from collections import Counter

import numpy as np
import pytest

from bench.replay import (
    CACHE_BYTES_PER_TOKEN,
    POLICIES,
    PageHistory,
    paired_reductions,
    replay,
    summarize,
)
from bench.step_costs import CONTEXTS, MOST_CHUNK_ROWS, ROWS, Bench, StepCosts, random_shape
from bench.traces import FAMILY_SHARES, Request, digest, make_trace, next_token, reply
from stride.runtime import CpuBackend
from stride.settings import ServingSettings

AMPLE_BYTES = 1 << 30


class RowCosts:
    def seconds(self, shape):
        return 1.0 + sum(rows for rows, _ in shape) / 1000


def common(first, second):
    return next((i for i, (a, b) in enumerate(zip(first, second, strict=False)) if a != b), None)


def test_traces_are_repeatable_and_follow_the_mix():
    trace = make_trace(3, 500, 2.0)
    assert digest(trace) == digest(make_trace(3, 500, 2.0))
    assert digest(trace) != digest(make_trace(4, 500, 2.0))
    assert len(trace) >= 500
    arrivals = [request.arrival_seconds for request in trace]
    assert arrivals == sorted(arrivals)
    counts = Counter(request.family for request in trace)
    for family, share in FAMILY_SHARES.items():
        assert counts[family] / len(trace) == pytest.approx(share, abs=0.02)


def test_sessions_share_exactly_what_they_should():
    sessions = {}
    for request in make_trace(5, 400, 2.0):
        sessions.setdefault(request.session, []).append(request)
    remainders = Counter()
    for requests in sessions.values():
        for earlier, later in itertools.pairwise(requests):
            shared = common(later.prompt, earlier.prompt + reply(earlier.prompt, 128))
            if later.family == "dialog":
                whole = earlier.prompt + reply(earlier.prompt, earlier.output_tokens)
                assert later.prompt[: len(whole)] == whole
            else:
                assert 256 <= shared < 2064
                remainders[shared % 16] += 1
    assert set(remainders) == set(range(16))


def test_replies_follow_the_last_token():
    assert len({next_token(token) for token in range(4096)}) == 4096
    assert reply((9, 5), 3) == (next_token(5), next_token(next_token(5)), reply((5,), 3)[2])


def test_costs_add_shared_rows_once_and_attention_per_chunk():
    cells = [
        {"rows": rows, "context": context, "seconds": 5 + rows + rows * context / 100}
        for rows in (1, 10, 20)
        for context in (0, 100)
    ]
    costs = StepCosts(cells, host_seconds=0.5)
    assert costs.seconds([(10, 100)]) == pytest.approx(0.5 + 5 + 10 + 10)
    assert costs.seconds([(15, 50)]) == pytest.approx(0.5 + 5 + 15 + 7.5)
    assert costs.seconds([(1, 100), (10, 0), (4, 50)]) == pytest.approx(0.5 + 5 + 15 + 1 + 2)
    for shape in ([(21, 0)], [(10, 101)], [(11, 0), (10, 0)]):
        with pytest.raises(ValueError, match="outside the measured range"):
            costs.seconds(shape)


def test_every_shape_the_replay_can_produce_is_covered():
    cells = [
        {"rows": rows, "context": context, "seconds": 1.0} for rows in ROWS for context in CONTEXTS
    ]
    costs = StepCosts(cells)
    generator = np.random.default_rng(0)
    for _ in range(2000):
        assert costs.seconds(random_shape(generator)) == pytest.approx(1.0)
    assert ServingSettings().rows_per_step <= ROWS[-1]
    assert ServingSettings().prompt_rows_per_request == MOST_CHUNK_ROWS


def test_bench_measures_the_requested_shape(toy_spec, toy_weights, monkeypatch):
    monkeypatch.setattr("bench.step_costs.CONTEXTS", (0, 32))
    monkeypatch.setattr("bench.step_costs.ROWS", (1, 16))
    monkeypatch.setattr("bench.step_costs.FILL_ROWS", 16)
    seen = []

    class Recorder(CpuBackend):
        def score_batch(self, batch):
            seen.append([(len(item.ids), item.cache.committed_tokens) for item in batch])
            return super().score_batch(batch)

    backend = Recorder(toy_spec, toy_weights, "scalar")
    bench = Bench(backend, toy_spec.vocabulary_rows, np.random.default_rng(0))
    for shape in ([(1, 32), (7, 20)], [(5, 0)], [(1, 9), (1, 31), (3, 4)]):
        assert bench.seconds(shape) > 0
        assert seen[-1] == shape


def test_one_request_is_timed_exactly():
    request = Request(0, "unique", 10.0, tuple(range(200)), 3)
    for policy in POLICIES.values():
        outcome = replay([request], RowCosts(), policy, AMPLE_BYTES)[0]
        assert outcome.finish_reason == "length"
        assert outcome.emitted_seconds == pytest.approx([12.2, 13.201, 14.202])


def test_requests_that_share_a_step_are_charged_together():
    trace = [
        Request(0, "unique", 0.0, tuple(range(50)), 2),
        Request(1, "unique", 0.0, tuple(range(1000, 1200)), 2),
    ]
    short, long = replay(trace, RowCosts(), POLICIES["full pages"], AMPLE_BYTES)
    first, second, third = 1.178, 1.178 + 1.073, 1.178 + 1.073 + 1.001
    assert short.emitted_seconds == pytest.approx([first, second])
    assert long.emitted_seconds == pytest.approx([second, third])


def test_a_free_copy_saves_exactly_the_matching_rows():
    shared = tuple(range(100, 139))
    first = Request(0, "branch", 0.0, (*shared, 1, 2, 3), 8)
    second = Request(0, "branch", 50.0, (*shared, 7, 8, 9, 10), 2)
    waits = {
        name: replay([first, second], RowCosts(), policy, AMPLE_BYTES)[1]
        for name, policy in POLICIES.items()
    }
    assert waits["no reuse"].first_token_seconds == pytest.approx(1.043)
    assert waits["full pages"].first_token_seconds == pytest.approx(1.043 - 0.032)
    assert waits["free copies"].first_token_seconds == pytest.approx(1.043 - 0.039)
    assert [waits[name].reused_tokens for name in POLICIES] == [0, 32, 39]


def test_an_incomplete_page_is_never_copied():
    shared = tuple(range(39))
    trace = [
        Request(0, "branch", 0.0, (*shared, 1, 2, 3), 2),
        Request(0, "branch", 50.0, (*shared, 7, 8), 2),
    ]
    outcome = replay(trace, RowCosts(), POLICIES["free copies"], AMPLE_BYTES)[1]
    assert outcome.reused_tokens == 32


def test_an_identical_prompt_still_runs_its_last_token():
    prompt = tuple(range(43))
    trace = [Request(0, "branch", at, prompt, 8) for at in (0.0, 50.0)]
    outcome = replay(trace, RowCosts(), POLICIES["free copies"], AMPLE_BYTES)[1]
    assert outcome.reused_tokens == 42


def test_page_history_only_matches_behind_the_same_prefix():
    history = PageHistory()
    history.add(tuple(range(40)))
    assert history.matching_rows((*range(20), 99, 98), 16) == 4
    assert history.matching_rows((99, *range(1, 20)), 16) == 0
    assert history.matching_rows(tuple(range(40)), 16) == 15
    assert history.matching_rows(tuple(range(40)), 32) == 0
    assert history.matching_rows(tuple(range(18)), 16) == 1


@pytest.mark.parametrize("cache_tokens", [8192, 1 << 16])
def test_replays_finish_every_request_at_any_memory_size(cache_tokens):
    trace = make_trace(1, 60, 0.05)
    reused = {}
    for name, policy in POLICIES.items():
        summary = summarize(replay(trace, RowCosts(), policy, cache_tokens * CACHE_BYTES_PER_TOKEN))
        assert summary["finished"] == summary["requests"] == len(trace)
        reused[name] = summary["reused_tokens"]
    assert reused["no reuse"] == 0 < reused["full pages"] < reused["free copies"]


def test_paired_reduction_of_equal_and_shifted_runs():
    base = [{"x": value} for value in (1.0, 2.0, 4.0)]
    halved = [{"x": run["x"] / 2} for run in base]
    runs = {"a": base, "b": halved}
    assert paired_reductions(runs, "x", "a", "a") == (0, 0, 0)
    assert paired_reductions(runs, "x", "a", "b") == (0.5, 0.5, 0.5)
