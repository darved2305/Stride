import argparse
import asyncio
import json
import os
import threading
import time

import httpx
import numpy as np
import pytest
import uvicorn

from bench import soak
from stride.engine import Engine
from stride.keys import digest
from stride.metrics import Histogram
from stride.runtime import open_backend
from stride.server import Service, create_app
from stride.settings import RuntimeSettings, ServingSettings
from stride.tenants import Tenant

MODEL = "toy"
KEYS = ["key-0", "key-1", "key-2"]


class ToyCodec:
    mapped_tokens = 64

    def encode(self, text):
        return [ord(character) % 60 for character in text][:40]

    def token_bytes(self, token):
        return bytes([48 + token])

    def render_chat(self, messages):
        return "".join(message["content"] for message in messages)


@pytest.fixture
def server(toy_spec, toy_weights):
    backend = open_backend("cpu-scalar", toy_spec, toy_weights)
    serving = ServingSettings(
        capacity_pages=48,
        tokens_per_page=8,
        most_new_tokens=24,
        default_new_tokens=8,
        stalled_seconds=20,
    )
    settings = RuntimeSettings(serving=serving)
    engine = Engine(toy_spec, backend, settings, 64)
    tenants = {digest(key): Tenant(key) for key in KEYS}
    app = create_app(Service(engine, ToyCodec(), MODEL, settings), lambda: tenants)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.005)
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}", engine
    server.should_exit = True
    thread.join(20)


def run(url, monkeypatch, seconds=2.0):
    original = soak.make_body

    def short_body(kind, generator, text, model):
        body = original(kind, generator, text, model)
        if kind not in soak.REFUSALS:
            body["max_tokens"] = min(body["max_tokens"], 20)
        return body

    monkeypatch.setattr(soak, "make_body", short_body)
    monkeypatch.setattr(soak, "FIXED_BODY", soak.FIXED_BODY | {"max_tokens": 12})
    monkeypatch.setattr(soak, "SAMPLE_SECONDS", 0.05)
    options = argparse.Namespace(seconds=seconds, users=6, pause_seconds=0.02, seed=1)
    text = "the quick brown fox jumps over the lazy dog. " * 8000
    return asyncio.run(soak.soak(url, KEYS, MODEL, text, os.getpid(), options))


def test_soak_of_a_healthy_server_finds_nothing(server, monkeypatch):
    url, _ = server
    tally, metrics = run(url, monkeypatch)
    assert tally.problems == []
    assert set(tally.kinds) == set(soak.KINDS)
    assert tally.statuses[200] > 20
    assert any(ending == "impatient: left" for ending in tally.endings)
    assert tally.fixed_runs > 3
    summary = soak.summarize(tally, metrics, 2)
    assert summary["requests"] == sum(tally.statuses.values())
    assert json.loads(json.dumps(summary)) == summary


def test_soak_notices_leaked_pages(server, monkeypatch):
    url, engine = server
    leaked = engine.storage.open(8)
    leaked_step = engine._backend.score([1, 2], leaked, 1)
    assert leaked_step.shape[0] == 1
    tally, _ = run(url, monkeypatch, 0.5)
    assert "held pages were left over" in tally.problems


def test_soak_notices_a_changed_answer(server, monkeypatch):
    url, engine = server
    original = engine._backend.score_batch
    calls = []

    def drift(batch):
        calls.append(1)
        return [logits * (1 if len(calls) < 60 else -1) for logits in original(batch)]

    monkeypatch.setattr(engine._backend, "score_batch", drift)
    with pytest.raises(ExceptionGroup) as failure:
        run(url, monkeypatch)
    assert "different answer" in str(failure.value.exceptions[0])


@pytest.mark.parametrize(
    ("last", "problem"),
    [
        ('data: {"error": {"code": "failed"}}\n\n', "chat request ended with failed"),
        ("", "chat request ended with cut off"),
        ("data: [DONE]\n\n", None),
    ],
)
def test_soak_notices_broken_streams(last, problem):
    def answer(request):
        return httpx.Response(200, text='data: {"choices": []}\n\n' + last)

    async def send():
        tally = soak.Tally()
        transport = httpx.MockTransport(answer)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            await soak.send(client, "chat", {}, 5, tally)
        return tally

    assert asyncio.run(send()).problems == ([problem] if problem else [])


def test_bodies_are_repeatable():
    text = "some words " * 5000
    for kind in soak.KINDS:
        first, second = (
            soak.make_body(kind, np.random.default_rng(3), text, MODEL) for _ in range(2)
        )
        assert first == second


def test_histogram_counts_are_cumulative():
    histogram = Histogram((1.0, 2.0))
    for value in (0.5, 1.0, 1.5, 9.0):
        histogram.add(value)
    values = soak.parse_metrics("\n".join(histogram.lines("x")))
    assert values == {
        'x_bucket{le="1.0"}': 2,
        'x_bucket{le="2.0"}': 3,
        'x_bucket{le="+Inf"}': 4,
        "x_sum": 12,
        "x_count": 4,
    }
