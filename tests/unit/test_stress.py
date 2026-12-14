from itertools import islice

import numpy as np
import pytest

from bench.stress import LONGEST_OUTPUT, SHORTEST_PROMPT, Sample, growth, requests, summarize


def test_requests_are_repeatable_and_fit_the_sequence_limit():
    source = list(range(5000))
    first = list(islice(requests(source, 1024, 3), 300))
    assert first == list(islice(requests(source, 1024, 3), 300))
    assert first != list(islice(requests(source, 1024, 4), 300))
    lengths = np.array([len(request.prompt_ids) for request in first])
    assert lengths.min() >= SHORTEST_PROMPT
    assert lengths.min() < 16
    assert lengths.max() > 512
    assert all(len(item.prompt_ids) + item.output_tokens <= 1024 for item in first)
    assert all(
        item.prompt_ids == source[item.prompt_ids[0] : item.prompt_ids[0] + len(item.prompt_ids)]
        for item in first
    )
    assert {item.speculate for item in first} == {True, False}
    assert {item.sampling.temperature == 0 for item in first} == {True, False}


def test_sampled_requests_use_different_seeds():
    chosen = islice(requests(list(range(5000)), 1024, 0), 100)
    seeds = [item.sampling.seed for item in chosen if item.sampling.temperature]
    assert len(set(seeds)) == len(seeds) > 1


def test_source_shorter_than_the_shortest_prompt_is_rejected():
    with pytest.raises(ValueError, match="too short"):
        next(requests([1, 2], 1024, 0))
    with pytest.raises(ValueError, match="too short"):
        next(requests(list(range(5000)), LONGEST_OUTPUT, 0))


def test_growth_ignores_the_settling_requests():
    assert growth([1, 900, 100, 100, 100, 100], 2) == 0
    assert growth([100, 100, 110, 120, 130, 140], 2) == 20
    with pytest.raises(ValueError, match="too short"):
        growth([1, 2, 3], 2)


def test_summary_splits_the_run_in_halves():
    samples = [Sample(float(i), 10, 5, 4.0 + (i >= 3), 1000 + 10 * i, 500) for i in range(6)]
    summary = summarize(samples, 0)
    assert summary["requests"] == 6
    assert summary["generated_tokens"] == 30
    assert summary["device_bytes_largest"] == 1050
    assert summary["device_bytes_growth"] == 30
    assert summary["resident_bytes_growth"] == 0
    assert summary["decode_milliseconds_first_half"] == 4
    assert summary["decode_milliseconds_second_half"] == 5
