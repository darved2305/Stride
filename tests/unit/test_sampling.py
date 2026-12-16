import math

import numpy as np
import pytest

from stride import _native
from stride.sampling import (
    SamplingError,
    SamplingSettings,
    choice_is_clear,
    choose_token,
    cumulative_distribution,
    penalize_repetition,
    philox4x32,
    top_margin,
    uniform,
)


def logits_for(*probabilities):
    with np.errstate(divide="ignore"):
        return np.log(np.array(probabilities, dtype=np.float32))


def distribution(logits, **settings):
    ids, cumulative = cumulative_distribution(
        logits, SamplingSettings(**({"temperature": 1.0} | settings)), 0.5
    )
    return ids.tolist(), np.diff(cumulative, prepend=0.0)


def sorted_distribution(logits, settings):
    ids = np.argsort(-logits, kind="stable")
    if settings.top_k:
        ids = ids[: settings.top_k]
    scaled = logits[ids].astype(np.float64) / settings.temperature
    probabilities = np.exp(scaled - scaled[0])
    kept = np.count_nonzero(probabilities >= settings.min_p)
    ids, probabilities = ids[:kept], probabilities[:kept]
    probabilities /= probabilities.sum()
    if settings.top_p < 1:
        kept = int(np.searchsorted(np.cumsum(probabilities), settings.top_p)) + 1
        ids, probabilities = ids[:kept], probabilities[:kept]
        probabilities /= probabilities.sum()
    cumulative = np.cumsum(probabilities)
    return ids, cumulative / cumulative[-1]


def sorted_choice(logits, settings, token_index):
    if settings.temperature == 0:
        return int(np.argmax(logits))
    ids, cumulative = sorted_distribution(logits, settings)
    return int(ids[np.searchsorted(cumulative, uniform(settings.seed, token_index), side="right")])


def sorted_choice_is_clear(logits, settings, token_index, margin):
    if settings.temperature == 0:
        return top_margin(logits) > margin
    ids, cumulative = sorted_distribution(logits, settings)
    draw = uniform(settings.seed, token_index)
    choice = int(np.searchsorted(cumulative, draw, side="right"))
    shift = margin / (4 * settings.temperature)
    if choice > 0 and (
        draw - cumulative[choice - 1] <= shift
        or logits[ids[choice - 1]] - logits[ids[choice]] <= margin
    ):
        return False
    if choice == len(ids) - 1:
        return len(ids) == 1
    return bool(
        cumulative[choice] - draw > shift and logits[ids[choice]] - logits[ids[choice + 1]] > margin
    )


def random_case(generator, vocabulary):
    logits = generator.normal(size=vocabulary) * generator.choice([0.1, 1, 4, 12])
    if generator.random() < 0.3:
        logits = np.round(logits)
    if generator.random() < 0.2:
        logits[generator.integers(0, vocabulary, max(1, vocabulary // 10))] = -np.inf
    settings = SamplingSettings(
        temperature=float(generator.choice([0.05, 0.3, 0.7, 1.0, 2.0])),
        top_k=int(generator.choice([0, 0, 1, 3, 20, 1000])),
        min_p=float(generator.choice([0.0, 0.0, 0.01, 0.2, 1.0])),
        top_p=float(generator.choice([1.0, 1.0, 0.5, 0.9, 0.999, 1e-9])),
        seed=int(generator.integers(0, 1 << 63)),
    )
    return logits.astype(np.float32), settings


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


@pytest.mark.parametrize("vocabulary", [1, 2, 5, 63, 64, 65, 300, 5000, 151936])
def test_ranked_sampling_matches_a_full_sort(vocabulary):
    generator = np.random.default_rng(vocabulary)
    cases = 40 if vocabulary > 10_000 else 400
    for _ in range(cases):
        logits, settings = random_case(generator, vocabulary)
        if np.isneginf(logits).all():
            continue
        for index in range(3):
            assert choose_token(logits, [], settings, index) == sorted_choice(
                logits, settings, index
            )
            assert choice_is_clear(logits, [], settings, index, 0.1) == sorted_choice_is_clear(
                logits, settings, index, 0.1
            )


def tricky_layouts():
    size = 151936
    ramp = np.arange(size, dtype=np.float32)
    strided = np.zeros(size, np.float32)
    strided[::64] = 1
    peaks_off_stride = np.zeros(size, np.float32)
    peaks_off_stride[1::64] = 1
    signed_zeros = np.where(np.arange(size) % 2, -0.0, 0.0).astype(np.float32)
    masked = np.random.default_rng(3).normal(size=size).astype(np.float32)
    masked[size // 2 :] = -np.inf
    return {
        "ascending": ramp,
        "descending": ramp[::-1].copy(),
        "constant": np.ones(size, np.float32),
        "on_stride": strided,
        "off_stride": peaks_off_stride,
        "signed_zeros": signed_zeros,
        "half_masked": masked,
        "few_levels": np.random.default_rng(4).integers(0, 3, size).astype(np.float32),
    }


@pytest.mark.parametrize("layout", sorted(tricky_layouts()))
@pytest.mark.parametrize("count", [1, 2, 20, 64, 512, 4096, 151935, 151936, 200000])
def test_ranking_matches_a_stable_sort(layout, count):
    logits = tricky_layouts()[layout]
    expected = np.argsort(-logits, kind="stable")[:count]
    np.testing.assert_array_equal(_native.ranked_ids(logits, count), expected)
    assert _native.largest_id(logits) == int(np.argmax(logits))


@pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize(
    "values",
    [
        [np.inf, np.nan],
        [np.nan, np.inf],
        [5, np.inf, np.nan, 7],
        [-np.inf, np.nan],
        [-np.inf, -np.inf, np.inf],
        [1, 2, 3, np.nan],
    ],
)
def test_any_nonfinite_logit_is_rejected_wherever_it_sits(values, temperature):
    with pytest.raises(SamplingError, match="NaN or positive infinity"):
        choose_token(np.array(values, np.float32), [], SamplingSettings(temperature=temperature), 0)


def test_repetition_penalty_is_applied_before_the_greedy_choice():
    logits = np.array([3.0, 2.9, -1.0], np.float32)
    settings = SamplingSettings(repetition_penalty=1.5)
    assert choose_token(logits, [0], settings, 0) == 1
    assert choose_token(logits, [2], settings, 0) == 0


def test_a_draw_at_the_end_of_the_ranked_prefix_still_sees_the_next_token():
    logits = np.full(200, -1000.0, np.float32)
    logits[:64] = -0.01 * np.arange(64, dtype=np.float32)
    margin = 0.001
    found = 0
    for seed in range(5000):
        settings = SamplingSettings(temperature=2.0, seed=seed)
        if sorted_choice(logits, settings, 0) != 63:
            continue
        found += 1
        assert choose_token(logits, [], settings, 0) == 63
        assert choice_is_clear(logits, [], settings, 0, margin) == sorted_choice_is_clear(
            logits, settings, 0, margin
        )
    assert found > 10


def test_complete_distributions_are_bit_identical_to_a_full_sort():
    generator = np.random.default_rng(11)
    for _ in range(2000):
        logits, settings = random_case(generator, int(generator.choice([2, 7, 40, 64])))
        if np.isneginf(logits).all():
            continue
        ids, cumulative = cumulative_distribution(logits, settings, 0.5)
        expected_ids, expected = sorted_distribution(logits, settings)
        np.testing.assert_array_equal(ids, expected_ids)
        assert cumulative.tobytes() == expected.tobytes()


@pytest.mark.parametrize("size", [1, 2, 63, 64, 65, 127, 1000, 151936])
def test_kept_weight_matches_double_precision_softmax(size):
    generator = np.random.default_rng(size)
    for _ in range(30):
        logits, settings = random_case(generator, size)
        if np.isneginf(logits).all():
            continue
        scaled = logits.astype(np.float64) / settings.temperature
        weights = np.exp(scaled - scaled.max())
        kept = weights[weights >= settings.min_p]
        tokens, total = _native.kept_weight(logits, settings.temperature, settings.min_p)
        assert tokens == kept.size
        assert total == pytest.approx(math.fsum(kept), rel=2e-15, abs=0)


def test_every_weight_is_within_one_part_in_1e15():
    distances = np.concatenate([np.geomspace(1e-12, 690, 4000), np.arange(0, 995) * math.log(2)])
    for distance in distances.astype(np.float32):
        logits = np.array([-distance, 0], np.float32)
        weight = math.exp(-float(distance))
        assert _native.kept_weight(logits, 1.0, weight * (1 - 1e-15))[0] == 2
        above = weight * (1 + 1e-15)
        assert _native.kept_weight(logits, 1.0, above)[0] == (above <= 1)


def test_largest_id_is_the_first_of_equal_logits():
    for size in (1, 5, 64, 65, 200):
        for first in range(size):
            logits = np.full(size, -3.0, np.float32)
            logits[first:] = 7
            assert _native.largest_id(logits) == first


@pytest.mark.parametrize("position", [0, 63, 64, 149])
def test_native_ranking_rejects_logits_that_are_not_numbers(position):
    logits = np.zeros(150, np.float32)
    logits[position] = np.nan
    for call in (
        lambda: _native.largest_id(logits),
        lambda: _native.ranked_ids(logits, 3),
        lambda: _native.kept_weight(logits, 1.0, 0.0),
    ):
        with pytest.raises(ValueError, match="numbers"):
            call()


def test_native_ranking_rejects_unusable_input():
    logits = np.zeros(4, np.float32)
    with pytest.raises(ValueError):
        _native.largest_id(logits[:0])
    with pytest.raises(ValueError):
        _native.largest_id(logits.reshape(2, 2))
    with pytest.raises(TypeError):
        _native.largest_id(logits.astype(np.float64))
    for temperature in (0.0, -1.0, math.nan):
        with pytest.raises(ValueError, match="temperature"):
            _native.kept_weight(logits, temperature, 0.0)
    with pytest.raises(ValueError, match="finite"):
        _native.kept_weight(np.full(4, -np.inf, np.float32), 1.0, 0.0)
    assert _native.ranked_ids(logits, 0).size == 0
