import gc
import time

import numpy as np
import pytest

from stride import _native
from stride.engine import Engine
from stride.runtime import BatchItem, open_backend
from stride.sampling import SamplingSettings
from stride.settings import RuntimeSettings, ServingSettings
from stride.tenants import Tenant
from stride.text import TextStream

BACKENDS = ("cpu-scalar", "cpu", "metal-fp32", "metal", "metal-int8")
CLOSE = {"cpu-scalar": 0.0, "cpu": 1e-5, "metal-fp32": 1e-5, "metal": 3e-2, "metal-int8": 3e-2}


class LetterCodec:
    mapped_tokens = 64

    def token_bytes(self, token):
        return bytes([48 + token])


@pytest.fixture(params=BACKENDS)
def backend_name(request):
    if request.param.startswith("metal") and not hasattr(_native, "MetalModel"):
        pytest.skip("this build does not include Metal")
    if request.param == "cpu" and not _native.accelerate_available():
        pytest.skip("this build does not include Accelerate")
    return request.param


@pytest.fixture
def backend(backend_name, toy_spec, toy_weights):
    return open_backend(backend_name, toy_spec, toy_weights)


def make_engine(toy_spec, backend, **changes):
    values = {"rows_per_step": 24, "prompt_rows_per_request": 20, "capacity_pages": 24}
    serving = ServingSettings(**values | {"tokens_per_page": 4} | changes)
    return Engine(toy_spec, backend, RuntimeSettings(serving=serving), 64)


def run(engine, ids, tokens=6, scope="", steps=1000):
    outputs = []
    stream = TextStream(LetterCodec(), ())
    engine.submit(ids, tokens, SamplingSettings(), stream, outputs.append, Tenant(scope))
    for _ in range(steps):
        if not engine.step():
            break
    return "".join(output.text for output in outputs), outputs[-1]


def difference(logits, expected):
    return np.sqrt(np.mean((logits - expected) ** 2) / np.mean(expected**2))


@pytest.mark.parametrize("page_tokens", [1, 4, 8, 16])
def test_reused_pages_give_the_same_logits(backend_name, backend, toy_spec, page_tokens):
    generator = np.random.default_rng(page_tokens)
    ids = generator.integers(0, 60, 40).tolist()
    storage = backend.create_storage(160 // page_tokens, page_tokens)
    first = storage.open_shared(40, ids, "a")
    backend.score(ids[:33], first, 1)
    first.publish()
    for shared in (page_tokens, 16, 32):
        prompt = ids[:shared] + generator.integers(0, 60, 40 - shared).tolist()
        prompt[shared] = (ids[shared] + 1) % 60
        follower = storage.open_shared(40, prompt, "a")
        assert follower.committed_tokens == shared
        fresh = backend.create_cache(40)
        backend.score(prompt[:shared], fresh, 1)
        rest = prompt[shared:]
        logits = backend.score(rest, follower, len(rest))
        expected = backend.score(rest, fresh, len(rest))
        assert difference(logits, expected) <= CLOSE[backend_name]
    backend.score(ids[33:], first, 7)
    whole = backend.create_cache(40)
    backend.score(ids[:33], whole, 1)
    del follower
    gc.collect()
    assert storage.usage().held_pages == -(-40 // page_tokens)


def test_followers_do_not_disturb_the_owner(backend, toy_spec):
    ids = np.random.default_rng(3).integers(0, 60, 40).tolist()
    storage = backend.create_storage(40, 4)
    shared, alone = storage.open_shared(40, ids, "a"), backend.create_storage(40, 4).open(40)
    for cache in (shared, alone):
        backend.score(ids[:18], cache, 1)
    shared.publish()
    followers = [storage.open_shared(40, ids[:17] + [n] * 10, "a") for n in range(3)]
    batch = [BatchItem([n] * 11, cache, 11) for n, cache in enumerate(followers)]
    results = backend.score_batch([*batch, BatchItem(ids[18:30], shared, 12)])
    private = [backend.create_cache(40) for _ in followers]
    for cache in private:
        backend.score(ids[:16], cache, 1)
    batch = [BatchItem([n] * 11, cache, 11) for n, cache in enumerate(private)]
    expected = backend.score_batch([*batch, BatchItem(ids[18:30], alone, 12)])
    np.testing.assert_array_equal(results[-1], expected[-1])
    for first in range(3):
        for second in range(first):
            assert difference(results[first], results[second]) > 1e-2
    del followers, batch
    gc.collect()
    np.testing.assert_array_equal(
        backend.score(ids[30:], shared, 10), backend.score(ids[30:], alone, 10)
    )


def test_engine_gives_the_same_text_with_and_without_sharing(toy_spec, toy_weights):
    backend = open_backend("cpu-scalar", toy_spec, toy_weights)
    generator = np.random.default_rng(0)
    sharing = make_engine(toy_spec, backend)
    separate = make_engine(toy_spec, backend, prefix_sharing=False)
    system = generator.integers(0, 60, 18).tolist()
    reused = 0
    for index in range(30):
        kept = int(generator.integers(0, 19))
        ids = system[:kept] + generator.integers(0, 60, int(generator.integers(1, 20))).tolist()
        text, last = run(sharing, ids)
        expected, unshared = run(separate, ids)
        assert text == expected, index
        assert unshared.reused_tokens == 0
        reused += last.reused_tokens
    assert reused > 100
    assert separate.storage.usage().idle_pages == 0


def test_a_reply_is_reused_in_the_next_turn(toy_spec, backend):
    engine = make_engine(toy_spec, backend)
    ids = [1, 2, 3, 4, 5]
    text, last = run(engine, ids, 12)
    assert last.reused_tokens == 0
    history = ids + [ord(character) - 48 for character in text]
    _, following = run(engine, [*history, 7, 8], 4)
    assert following.reused_tokens == (len(history) - 1) // 4 * 4


def test_scopes_do_not_share(toy_spec, backend):
    engine = make_engine(toy_spec, backend)
    ids = list(range(20))
    run(engine, ids, scope="a")
    assert run(engine, ids, scope="b")[1].reused_tokens == 0
    assert run(engine, ids, scope="a")[1].reused_tokens == 16


def test_reused_tokens_are_counted_once_per_request(toy_spec, backend):
    engine = make_engine(toy_spec, backend, prompt_rows_per_request=3)
    ids = list(range(20))
    run(engine, ids[:9], 2)
    _, last = run(engine, ids, 2)
    assert last.reused_tokens == 8
    assert engine.metrics.tokens["reused"] == 8
    assert engine.metrics.tokens["prompt"] == 9 + 12


def test_a_running_request_shares_its_prompt(toy_spec, backend):
    engine = make_engine(toy_spec, backend)
    ids = list(range(20))
    run(engine, ids, 12, steps=2)
    assert engine.counts() == (1, 0)
    assert run(engine, ids, 2)[1].reused_tokens == 16


def test_waiting_requests_take_room_from_idle_prefixes(toy_spec, backend):
    engine = make_engine(toy_spec, backend, capacity_pages=8)
    for first in range(6):
        _, last = run(engine, [first] * 20, 8)
        assert last.finish_reason in ("length", "stop")
    usage = engine.storage.usage()
    assert usage.held_pages == 0
    assert usage.free_pages + usage.idle_pages == 8


def test_idle_prefixes_expire_without_traffic(toy_spec, toy_weights):
    backend = open_backend("cpu-scalar", toy_spec, toy_weights)
    engine = make_engine(toy_spec, backend, prefix_idle_seconds=0.2)
    run(engine, list(range(20)))
    assert engine.storage.usage().idle_pages > 0
    engine.start()
    deadline = time.monotonic() + 10
    while engine.storage.usage().idle_pages and time.monotonic() < deadline:
        time.sleep(0.01)
    engine.stop()
    assert engine.storage.usage().free_pages == 24


def test_failed_batch_can_be_rolled_back_next_to_shared_pages(toy_spec, toy_weights):
    backend = open_backend("cpu-scalar", toy_spec, toy_weights)
    storage = backend.create_storage(8, 4)
    ids = list(range(12))
    cache, other = storage.open_shared(12, ids, "a"), storage.open_shared(12, ids, "a")
    backend.score(ids[:8], cache, 1)
    cache.publish()
    with pytest.raises(ValueError, match="vocabulary"):
        backend.score_batch([BatchItem(ids[8:], cache, 1), BatchItem([10**6], other, 1)])
    assert cache.committed_tokens == 8
    assert storage.open_shared(12, ids, "a").committed_tokens == 8


def test_requests_arriving_together_compute_a_shared_prompt_once(toy_spec, backend):
    generator = np.random.default_rng(1)
    system = generator.integers(0, 60, 40).tolist()
    questions = [generator.integers(0, 60, 3).tolist() for _ in range(4)]
    alone = []
    for question in questions:
        engine = make_engine(toy_spec, backend, prompt_rows_per_request=8)
        alone.append(run(engine, system + question, 6)[0])
    engine = make_engine(toy_spec, backend, prompt_rows_per_request=8)
    replies = []
    for question in questions:
        outputs = []
        engine.submit(
            system + question, 6, SamplingSettings(), TextStream(LetterCodec(), ()), outputs.append
        )
        replies.append(outputs)
    for _ in range(1000):
        if not engine.step():
            break
    assert ["".join(output.text for output in outputs) for outputs in replies] == alone
    assert [outputs[-1].reused_tokens for outputs in replies] == [0, 40, 40, 40]
    assert engine.metrics.tokens["prompt"] == 43 + 3 * 3
    assert engine.storage.usage().held_pages == 0


def test_a_different_key_does_not_wait_for_a_shared_prompt(toy_spec, backend):
    engine = make_engine(toy_spec, backend, prompt_rows_per_request=8)
    ids = list(range(40))
    stream = TextStream(LetterCodec(), ())
    engine.submit(ids, 2, SamplingSettings(), stream, lambda output: None, Tenant("a"))
    engine.step()
    engine.submit(ids, 2, SamplingSettings(), stream, lambda output: None, Tenant("b"))
    engine.step()
    assert engine.counts() == (2, 0)


def test_many_overlapping_requests_at_once_match_no_sharing(toy_spec, toy_weights):
    backend = open_backend("cpu-scalar", toy_spec, toy_weights)
    generator = np.random.default_rng(2)
    system = generator.integers(0, 60, 30).tolist()
    prompts = [
        system[: int(generator.integers(0, 31))]
        + generator.integers(0, 60, int(generator.integers(1, 12))).tolist()
        for _ in range(24)
    ]

    def replies(engine):
        collected = []
        for index, prompt in enumerate(prompts):
            outputs = []
            stream = TextStream(LetterCodec(), ())
            tenant = Tenant("ab"[index % 2])
            engine.submit(prompt, 6, SamplingSettings(), stream, outputs.append, tenant)
            collected.append(outputs)
        for _ in range(5000):
            if not engine.step():
                break
        assert engine.counts() == (0, 0)
        return ["".join(output.text for output in outputs) for outputs in collected]

    sharing = make_engine(toy_spec, backend, prompt_rows_per_request=5, most_waiting=40)
    separate = make_engine(
        toy_spec, backend, prompt_rows_per_request=5, most_waiting=40, prefix_sharing=False
    )
    assert replies(sharing) == replies(separate)
    assert sharing.metrics.tokens["reused"] > 100
    assert sharing.storage.usage().held_pages == 0
