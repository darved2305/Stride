import numpy as np
import pytest

from stride import generation
from stride.generation import RequestError, generate
from stride.runtime import open_backend
from stride.sampling import SamplingSettings, top_margin
from stride.settings import SettingsError, SpeculationSettings
from stride.speculation import LookupDrafter


class PlainStream:
    mapped_tokens = 64
    stopped = False

    def push(self, token):
        return str(token)

    def finish(self):
        return ""


def run(spec, backend, prompt, tokens, speculation, **sampling):
    events = generate(
        spec,
        backend,
        prompt,
        tokens,
        SamplingSettings(**sampling),
        PlainStream(),
        spec.max_positions,
        speculation=speculation,
    )
    return list(events)


@pytest.mark.parametrize("backend_name", ["numpy", "cpu-scalar"])
@pytest.mark.parametrize(
    "sampling",
    [{}, {"repetition_penalty": 1.3}, {"temperature": 0.3, "seed": 5}, {"temperature": 2.0}],
)
@pytest.mark.parametrize(
    "settings",
    [
        SpeculationSettings(),
        SpeculationSettings(shortest_match=1, initial_draft_tokens=32),
        SpeculationSettings(shortest_match=1, recheck_margin=99),
    ],
)
def test_speculation_never_changes_the_output(
    toy_spec, toy_weights, backend_name, sampling, settings
):
    backend = open_backend(backend_name, toy_spec, toy_weights)
    generator = np.random.default_rng(0)
    for _ in range(6):
        pattern = generator.integers(0, 64, 4).tolist()
        prompt = (pattern * 5)[: int(generator.integers(1, 20))]
        plain = run(toy_spec, backend, prompt, 40, None, **sampling)
        assert run(toy_spec, backend, prompt, 40, settings, **sampling) == plain


def test_accepted_drafts_reduce_the_number_of_passes(toy_spec, toy_weights, monkeypatch):
    backend = open_backend("numpy", toy_spec, toy_weights)
    passes = []
    original = backend.score

    def counted(ids, cache, logit_rows):
        passes.append(len(ids))
        return original(ids, cache, logit_rows)

    monkeypatch.setattr(backend, "score", counted)
    monkeypatch.setattr(generation, "choose_token", lambda logits, history, *rest: history[-3])
    events = run(toy_spec, backend, [1, 2, 3] * 3, 40, SpeculationSettings(recheck_margin=0))
    assert [event.token for event in events] == ([1, 2, 3] * 14)[:40]
    assert len(passes) < 10


@pytest.mark.parametrize(
    "sampling",
    [
        {},
        {"repetition_penalty": 1.2},
        {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "seed": 3},
        {"temperature": 1.5, "min_p": 0.02, "seed": 4},
    ],
)
def test_close_decisions_are_recomputed_alone(toy_spec, toy_weights, monkeypatch, sampling):
    backend = open_backend("numpy", toy_spec, toy_weights)
    expected = run(toy_spec, backend, [1, 2, 3] * 4, 50, None, **sampling)
    original = backend.score

    def disturbed(ids, cache, logit_rows):
        logits = original(ids, cache, logit_rows)
        if logit_rows > 1:
            logits += np.random.default_rng(len(ids)).uniform(-0.4, 0.4, logits.shape)
        return logits

    monkeypatch.setattr(backend, "score", disturbed)
    settings = SpeculationSettings(shortest_match=1, recheck_margin=0.8)
    assert run(toy_spec, backend, [1, 2, 3] * 4, 50, settings, **sampling) == expected


def test_stop_token_inside_a_draft_ends_generation(toy_spec, toy_weights, monkeypatch):
    backend = open_backend("numpy", toy_spec, toy_weights)
    monkeypatch.setattr(generation, "choose_token", lambda logits, history, *rest: history[-3])
    events = run(toy_spec, backend, [1, 2, 63] * 3, 40, SpeculationSettings(recheck_margin=0))
    assert [event.token for event in events] == [1, 2, 63]
    assert events[-1].finish_reason == "stop"


def test_drafter_copies_the_latest_earlier_continuation():
    settings = SpeculationSettings(initial_draft_tokens=3)
    drafter = LookupDrafter(settings, [1, 2, 8, 9, 1, 2, 5, 6, 7, 1, 2])
    assert drafter.propose(10) == [5, 6, 7]
    assert drafter.propose(2) == [5, 6]
    assert drafter.propose(0) == []


def test_drafter_prefers_the_longest_match_and_repeats_cycles():
    settings = SpeculationSettings(initial_draft_tokens=5)
    assert LookupDrafter(settings, [7, 1, 2, 3, 0, 1, 2, 4, 7, 1, 2]).propose(1) == [3]
    assert LookupDrafter(settings, [4, 5, 4, 5]).propose(5) == [4, 5, 4, 5, 4]
    assert LookupDrafter(settings, [1, 2, 3]).propose(5) == []


def test_draft_length_follows_acceptance():
    settings = SpeculationSettings(most_draft_tokens=8)
    drafter = LookupDrafter(settings, [1] * 10)
    lengths = []
    for accepted in (4, 8, 8, 3, 0):
        lengths.append(len(drafter.propose(100)))
        drafter.record(lengths[-1], accepted)
    assert lengths == [4, 8, 8, 8, 3]
    assert len(drafter.propose(100)) == 2


def test_speculation_needs_the_cache(toy_spec, toy_weights):
    backend = open_backend("numpy", toy_spec, toy_weights)
    with pytest.raises(RequestError, match="cache"):
        next(
            generate(
                toy_spec,
                backend,
                [1],
                2,
                SamplingSettings(),
                PlainStream(),
                64,
                use_cache=False,
                speculation=SpeculationSettings(),
            )
        )


def test_margin_is_the_gap_to_the_second_choice():
    assert top_margin(np.array([1, 5, 3], np.float32)) == 2
    assert top_margin(np.array([4, 4], np.float32)) == 0
    assert top_margin(np.array([4], np.float32)) == np.inf


@pytest.mark.parametrize(
    "values",
    [
        {"shortest_match": 5},
        {"shortest_match": 0},
        {"initial_draft_tokens": 64},
        {"initial_draft_tokens": 1},
        {"recheck_margin": -1},
        {"recheck_margin": float("nan")},
    ],
)
def test_invalid_speculation_settings_are_rejected(values):
    with pytest.raises(SettingsError):
        SpeculationSettings(**values)
