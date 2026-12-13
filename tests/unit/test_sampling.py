import math

import numpy as np
import pytest

from stride.sampling import (
    SamplingError,
    SamplingSettings,
    choice_is_clear,
    choose_token,
    filtered_distribution,
    penalize_repetition,
    philox4x32,
    uniform,
)


def logits_for(*probabilities):
    with np.errstate(divide="ignore"):
        return np.log(np.array(probabilities, dtype=np.float32))


def distribution(logits, **settings):
    ids, probabilities = filtered_distribution(
        logits, SamplingSettings(**({"temperature": 1.0} | settings))
    )
    return ids.tolist(), probabilities


@pytest.mark.parametrize(
    ("counter", "key", "expected"),
    [
        ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
        (
            (0xFFFFFFFF,) * 4,
            (0xFFFFFFFF,) * 2,
            (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD),
        ),
        (
            (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
            (0xA4093822, 0x299F31D0),
            (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
        ),
    ],
)
def test_philox_matches_published_vectors(counter, key, expected):
    assert philox4x32(counter, key) == expected


def test_uniform_uses_both_seed_words_and_the_token_index():
    draws = {uniform(seed, index) for seed in (0, 1, 1 << 32, 2**64 - 1) for index in range(4)}
    assert len(draws) == 16
    assert all(0 < draw < 1 for draw in draws)
    assert uniform(0, 0) == (0x6627E8D5 + 0.5) / 2**32


def test_penalty_applies_once_per_distinct_id():
    logits = np.array([4, -2, 4, 0], np.float32)
    assert penalize_repetition(logits, [0, 1, 0, 0, 3], 2.0).tolist() == [2, -4, 4, 0]
    assert logits.tolist() == [4, -2, 4, 0]


def test_penalty_changes_a_greedy_choice():
    logits = np.array([4, 3], np.float32)
    assert choose_token(logits, [0], SamplingSettings(), 0) == 0
    assert choose_token(logits, [0], SamplingSettings(repetition_penalty=2.0), 0) == 1


def test_top_p_keeps_the_token_that_crosses_the_threshold():
    ids, probabilities = distribution(logits_for(0.6, 0.25, 0.15), top_p=0.8)
    assert ids == [0, 1]
    np.testing.assert_allclose(probabilities, [0.6 / 0.85, 0.25 / 0.85], rtol=1e-6)


def test_exact_top_p_threshold_is_inclusive():
    logits = np.array([2, 1, 1, 0], np.float32) * np.float32(math.log(2))
    ids, _ = distribution(np.zeros(4, np.float32), top_p=0.5)
    assert ids == [0, 1]
    ids, probabilities = distribution(logits, top_p=1e-9)
    assert ids == [0]
    assert probabilities.tolist() == [1.0]


def test_top_k_breaks_ties_by_smallest_id():
    assert distribution(np.array([1, 3, 3, 3], np.float32), top_k=2)[0] == [1, 2]
    many_ties = np.random.default_rng(0).integers(0, 2, 5000).astype(np.float32)
    assert distribution(many_ties, top_k=50)[0] == np.flatnonzero(many_ties)[:50].tolist()


def test_draw_on_a_boundary_selects_the_next_token(monkeypatch):
    monkeypatch.setattr("stride.sampling.uniform", lambda seed, token_index: 0.5)
    logits = np.array([1, 1, -np.inf], np.float32)
    assert choose_token(logits, [], SamplingSettings(temperature=1.0), 0) == 1


def test_min_p_is_relative_to_the_largest_probability():
    logits = logits_for(0.5, 0.3, 0.15, 0.05)
    assert distribution(logits, min_p=0.25)[0] == [0, 1, 2]
    assert distribution(np.zeros(3, np.float32), min_p=1.0)[0] == [0, 1, 2]


def test_min_p_runs_before_top_p():
    ids, probabilities = distribution(logits_for(0.4, 0.3, 0.2, 0.1), min_p=0.6, top_p=0.57)
    assert ids == [0]
    assert probabilities.tolist() == [1.0]


def test_temperature_sharpens_the_distribution():
    _, probabilities = distribution(logits_for(0.6, 0.4), temperature=0.5)
    np.testing.assert_allclose(probabilities, [0.36 / 0.52, 0.16 / 0.52], rtol=1e-6)


def test_zero_temperature_ignores_the_filters():
    logits = np.array([1, 5, 5, 2], np.float32)
    for top_p in (0.1, 0.5, 1.0):
        assert choose_token(logits, [], SamplingSettings(top_p=top_p, seed=9), 3) == 1


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_nonfinite_logits_are_rejected(bad, temperature):
    settings = SamplingSettings(temperature=temperature)
    with pytest.raises(SamplingError):
        choose_token(np.array([0, bad], np.float32), [], settings, 0)
    with pytest.raises(SamplingError, match="allowed"):
        choose_token(np.full(3, -np.inf, np.float32), [], settings, 0)


@pytest.mark.parametrize(
    "settings",
    [
        {"temperature": -0.1},
        {"temperature": math.nan},
        {"temperature": 2.1},
        {"top_k": -1},
        {"min_p": 1.1},
        {"top_p": 0.0},
        {"top_p": 1.1},
        {"repetition_penalty": 0.0},
        {"seed": -1},
        {"seed": 1 << 64},
    ],
)
def test_invalid_settings_are_rejected(settings):
    with pytest.raises(SamplingError):
        SamplingSettings(**settings)


def test_draws_do_not_depend_on_other_sequences():
    logits = np.random.default_rng(0).normal(size=50).astype(np.float32)
    first = SamplingSettings(temperature=1.0, seed=1)
    second = SamplingSettings(temperature=1.0, seed=2)
    alone = [choose_token(logits, [], first, index) for index in range(20)]
    interleaved = []
    for index in range(20):
        interleaved.append(choose_token(logits, [], first, index))
        if index < 5:
            choose_token(logits, [], second, index)
    assert interleaved == alone
    assert alone != [choose_token(logits, [], second, index) for index in range(20)]


def test_sample_frequencies_match_the_distribution():
    probabilities = np.array([0.5, 0.0, 0.25, 0.15, 0.1])
    settings = SamplingSettings(temperature=1.0, seed=2026)
    draws = 100_000
    tokens = [choose_token(logits_for(*probabilities), [], settings, i) for i in range(draws)]
    counts = np.bincount(tokens, minlength=5)
    assert counts[1] == 0
    possible = probabilities > 0
    expected = draws * probabilities[possible]
    chi_square = float(np.sum((counts[possible] - expected) ** 2 / expected))
    critical_value_three_degrees_p_001 = 16.266
    assert chi_square < critical_value_three_degrees_p_001


def test_clear_choices_survive_bounded_logit_changes():
    generator = np.random.default_rng(8)
    margin = 0.1
    clear = 0
    for trial in range(3000):
        logits = generator.normal(scale=2, size=12).astype(np.float32)
        settings = SamplingSettings(
            temperature=float(generator.choice([0.0, 0.5, 1.0, 2.0])),
            top_k=int(generator.choice([0, 6])),
            seed=trial,
        )
        if not choice_is_clear(logits, [], settings, 0, margin):
            continue
        clear += 1
        expected = choose_token(logits, [], settings, 0)
        for _ in range(5):
            change = generator.uniform(-margin / 2, margin / 2, 12).astype(np.float32)
            assert choose_token(logits + change, [], settings, 0) == expected
    assert clear > 1000
