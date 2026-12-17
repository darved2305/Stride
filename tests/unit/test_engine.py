import threading

import numpy as np
import pytest

from stride import _native
from stride.engine import Engine, EngineStoppedError
from stride.generation import RequestError, generate
from stride.runtime import open_backend
from stride.sampling import SamplingSettings
from stride.settings import RuntimeSettings, ServingSettings
from stride.tenants import ANONYMOUS, Tenant
from stride.text import TextStream


class LetterCodec:
    mapped_tokens = 64

    def token_bytes(self, token):
        return bytes([48 + token])


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class Collector:
    def __init__(self):
        self.outputs = []
        self.ended = threading.Event()

    def __call__(self, output):
        self.outputs.append(output)
        if output.finish_reason:
            self.ended.set()

    @property
    def text(self):
        return "".join(output.text for output in self.outputs)

    @property
    def reason(self):
        return self.outputs[-1].finish_reason if self.outputs else None


def make_settings(**changes):
    values = {"rows_per_step": 12, "prompt_rows_per_request": 5, "capacity_pages": 16}
    values |= {"tokens_per_page": 8} | changes
    return RuntimeSettings(serving=ServingSettings(**values))


@pytest.fixture(params=["cpu-scalar", "metal"])
def backend(request, toy_spec, toy_weights):
    if request.param == "metal" and not hasattr(_native, "MetalModel"):
        pytest.skip("this build does not include Metal")
    return open_backend(request.param, toy_spec, toy_weights)


@pytest.fixture
def make_engine(toy_spec, backend):
    def make(clock=None, **changes):
        arguments = () if clock is None else (clock,)
        return Engine(toy_spec, backend, make_settings(**changes), 64, *arguments)

    return make


def submit(engine, ids, tokens=8, sampling=None, stops=()):
    collector = Collector()
    stream = TextStream(LetterCodec(), stops)
    ticket = engine.submit(ids, tokens, sampling or SamplingSettings(), stream, collector)
    return ticket, collector


def drain(engine):
    for _ in range(1000):
        if not engine.step():
            return
    raise AssertionError("the engine never became idle")


def test_concurrent_requests_match_running_alone(toy_spec, backend, make_engine):
    generator = np.random.default_rng(0)
    engine = make_engine()
    requests = []
    for index in range(12):
        ids = generator.integers(0, 60, int(generator.integers(1, 30))).tolist()
        sampling = SamplingSettings(
            temperature=float(index % 2), top_k=20, seed=index, repetition_penalty=1.1
        )
        tokens = int(generator.integers(1, 20))
        requests.append((ids, sampling, tokens, submit(engine, ids, tokens, sampling)[1]))
    drain(engine)
    for ids, sampling, tokens, collector in requests:
        events = list(
            generate(toy_spec, backend, ids, tokens, sampling, TextStream(LetterCodec()), 64)
        )
        assert collector.text == "".join(event.text for event in events)
        assert collector.reason == events[-1].finish_reason
        assert collector.outputs[-1].generated_tokens == len(events)
    usage = engine.storage.usage()
    assert usage.free_pages + usage.idle_pages == usage.capacity_pages
    assert engine.storage.drop_idle(0) == usage.idle_pages
    assert engine.storage.usage().free_pages == usage.capacity_pages


def test_stop_string_ends_one_request_only(make_engine):
    engine = make_engine()
    _, plain = submit(engine, [1, 2, 3], 12)
    drain(engine)
    stop = plain.text[4:6]
    _, stopped = submit(engine, [1, 2, 3], 12, stops=(stop,))
    _, other = submit(engine, [1, 2, 3], 12)
    drain(engine)
    assert stopped.reason == "stop"
    assert stopped.text == plain.text[: plain.text.index(stop)]
    assert other.text == plain.text


def test_text_held_for_a_stop_string_is_returned_at_the_end(make_engine):
    engine = make_engine()
    _, plain = submit(engine, [1, 2, 3], 6)
    drain(engine)
    _, held = submit(engine, [1, 2, 3], 6, stops=(plain.text[-1] + "never",))
    drain(engine)
    assert held.text == plain.text


@pytest.mark.parametrize("steps", [0, 1, 4])
def test_cancelling_releases_memory_and_leaves_others_alone(make_engine, steps):
    engine = make_engine()
    _, alone = submit(engine, [4, 5, 6], 12)
    drain(engine)
    ticket, cancelled = submit(engine, [9] * 20, 12)
    _, other = submit(engine, [4, 5, 6], 12)
    for _ in range(steps):
        engine.step()
    engine.cancel(ticket)
    engine.cancel(ticket)
    drain(engine)
    assert cancelled.reason == "cancelled"
    assert sum(output.finish_reason is not None for output in cancelled.outputs) == 1
    assert other.text == alone.text
    assert engine.storage.usage().held_pages == 0


def test_waiting_and_running_requests_time_out(make_engine):
    clock = Clock()
    engine = make_engine(clock, most_active=1, queue_seconds=5, request_seconds=60)
    _, running = submit(engine, [1], 30)
    _, waiting = submit(engine, [2], 30)
    engine.step()
    clock.now = 5.5
    engine.step()
    assert waiting.reason == "timeout"
    assert running.reason is None
    clock.now = 60.5
    engine.step()
    assert running.reason == "timeout"
    assert engine.storage.usage().held_pages == 0


def test_slow_reader_is_paused_then_dropped(make_engine):
    clock = Clock()
    engine = make_engine(clock, most_pending_events=3, stalled_seconds=2)
    ticket, slow = submit(engine, [1, 2], 30)
    _, quick = submit(engine, [1, 2], 3)
    for _ in range(10):
        engine.step()
    assert len(slow.outputs) == 3
    assert quick.reason == "length"
    for _ in range(2):
        engine.acknowledge(ticket)
    engine.step()
    assert len(slow.outputs) == 4
    for _ in range(5):
        engine.step()
    assert len(slow.outputs) == 5
    clock.now = 2.5
    engine.step()
    assert slow.reason == "timeout"


@pytest.mark.parametrize("error", [RuntimeError("device lost"), MemoryError()])
def test_failed_step_ends_its_requests_and_the_engine_continues(
    make_engine, backend, monkeypatch, error
):
    engine = make_engine()
    _, first = submit(engine, [1, 2], 5)
    with monkeypatch.context() as patch:

        def fail(batch):
            raise error

        patch.setattr(backend, "score_batch", fail)
        engine.step()
    assert first.reason == "failed"
    assert engine.storage.usage().held_pages == 0
    _, second = submit(engine, [1, 2], 5)
    drain(engine)
    assert second.reason == "length"


def test_invalid_requests_are_rejected_before_queueing(make_engine):
    engine = make_engine()
    for ids, tokens in (([], 4), ([1], 0), ([64], 4), ([1] * 60, 5)):
        with pytest.raises(RequestError):
            submit(engine, ids, tokens)
    assert engine.counts() == (0, 0)


def test_threaded_engine_serves_and_stops(make_engine):
    engine = make_engine()
    engine.start()
    collectors = [submit(engine, [index, 3, 7], 10)[1] for index in range(8)]
    assert all(collector.ended.wait(20) for collector in collectors)
    assert {collector.reason for collector in collectors} <= {"length", "stop"}
    assert engine.running
    engine.stop()
    assert not engine.running
    with pytest.raises(EngineStoppedError):
        submit(engine, [1], 2)


def test_stopping_ends_open_requests(make_engine):
    engine = make_engine(most_pending_events=1, stalled_seconds=1000)
    engine.start()
    _, collector = submit(engine, [1, 2, 3], 30)
    engine.stop()
    assert collector.reason == "cancelled"


def test_worker_crash_ends_every_request(make_engine, backend, monkeypatch):
    def crash(batch):
        raise TypeError("unexpected")

    monkeypatch.setattr(backend, "score_batch", crash)
    monkeypatch.setattr(threading, "excepthook", lambda arguments: None)
    engine = make_engine()
    _, collector = submit(engine, [1, 2, 3], 30)
    engine.start()
    assert collector.ended.wait(20)
    assert collector.reason == "failed"
    engine.stop()
    assert not engine.running


def test_sampling_threads_do_not_change_replies(make_engine):
    def replies(threads):
        engine = make_engine(sampling_threads=threads)
        collectors = [
            submit(
                engine,
                [index + 1, 2, 3],
                16,
                SamplingSettings(temperature=1.5, top_p=0.95, seed=index),
            )[1]
            for index in range(8)
        ]
        drain(engine)
        engine.stop()
        return [collector.text for collector in collectors]

    alone = replies(1)
    assert len(set(alone)) > 4
    assert replies(4) == alone


def test_clients_can_submit_and_cancel_while_tokens_are_chosen(make_engine, monkeypatch):
    engine = make_engine()
    sampling = SamplingSettings(temperature=1.0)
    first, _ = submit(engine, [1, 2, 3], 8, sampling)
    submit(engine, [4, 5, 6], 8, sampling)
    choosing, resume = threading.Event(), threading.Event()
    choose = Engine._choose

    def wait_then_choose(*arguments):
        choosing.set()
        assert resume.wait(10)
        return choose(*arguments)

    monkeypatch.setattr(Engine, "_choose", wait_then_choose)
    stepping = threading.Thread(target=engine.step)
    stepping.start()
    assert choosing.wait(10)
    late = []
    client = threading.Thread(
        target=lambda: (late.append(submit(engine, [7, 8], 4)[1]), engine.cancel(first))
    )
    client.start()
    client.join(5)
    blocked = client.is_alive()
    resume.set()
    stepping.join()
    client.join()
    assert not blocked
    drain(engine)
    assert first.finish_reason == "cancelled"
    assert late[0].reason == "length"


def test_a_paused_reader_can_still_be_cancelled(make_engine):
    engine = make_engine(most_pending_events=2, stalled_seconds=1000)
    ticket, paused = submit(engine, [1, 2], 30)
    _, other = submit(engine, [3, 4], 2)
    for _ in range(8):
        engine.step()
    assert len(paused.outputs) == 2
    engine.cancel(ticket)
    engine.step()
    assert paused.reason == "cancelled"
    drain(engine)
    assert other.reason in ("length", "stop")
    assert engine.storage.usage().held_pages == 0


def test_stopping_waits_only_for_the_step_in_flight(make_engine, backend, monkeypatch):
    scoring, resume = threading.Event(), threading.Event()
    score_batch = backend.score_batch

    def held_score_batch(batch):
        scoring.set()
        assert resume.wait(10)
        return score_batch(batch)

    monkeypatch.setattr(backend, "score_batch", held_score_batch)
    engine = make_engine()
    engine.start()
    _, collector = submit(engine, [1, 2, 3], 30)
    assert scoring.wait(10)
    stopping = threading.Thread(target=engine.stop)
    stopping.start()
    stopping.join(0.2)
    assert stopping.is_alive()
    resume.set()
    stopping.join(10)
    assert not stopping.is_alive()
    assert collector.reason == "cancelled"
    assert engine.storage.usage().held_pages == 0


def test_engines_can_start_and_stop_many_times(make_engine):
    threads_before = threading.active_count()
    for round_number in range(20):
        engine = make_engine()
        engine.start()
        sampling = SamplingSettings(temperature=1.0, seed=round_number)
        collectors = [submit(engine, [1, 2, index], 4, sampling)[1] for index in range(3)]
        assert all(collector.ended.wait(20) for collector in collectors)
        engine.stop()
        assert engine.storage.usage().held_pages == 0
        assert threading.active_count() == threads_before


def test_each_key_keeps_a_bounded_share_of_cached_prompts(make_engine):
    clock = Clock()
    engine = make_engine(clock, most_idle_pages_per_tenant=3, capacity_pages=32)
    named, anonymous = Tenant("a"), ANONYMOUS
    prompts = [[first] * 17 for first in (1, 2, 3)]
    for tenant in (named, anonymous):
        for prompt in prompts:
            collector = Collector()
            engine.submit(
                prompt, 1, SamplingSettings(), TextStream(LetterCodec()), collector, tenant
            )
            drain(engine)
            clock.now += 0.1
    assert engine.storage.idle_pages_by_scope() == {"": 6, "a": 6}
    clock.now += 1.0
    engine.step()
    assert engine.storage.idle_pages_by_scope() == {"": 6, "a": 3}
    reused = []
    for prompt in prompts:
        collector = Collector()
        engine.submit(prompt, 1, SamplingSettings(), TextStream(LetterCodec()), collector, named)
        drain(engine)
        reused.append(collector.outputs[-1].reused_tokens)
    assert reused == [0, 8, 16]
