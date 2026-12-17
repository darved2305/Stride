import asyncio
import contextlib
import json
import threading
import time
from collections import Counter
from contextlib import contextmanager

import httpx
import pytest
import uvicorn

from bench.soak import parse_metrics
from stride.engine import Engine
from stride.keys import KeyFile, add_key, digest
from stride.runtime import open_backend
from stride.server import RequestList, Service, create_app
from stride.settings import RuntimeSettings, ServingSettings
from stride.tenants import Tenant
from stride.text import TextError

MODEL = "toy"
TENANTS = {
    digest("key-a"): Tenant("a"),
    digest("key-b"): Tenant("b", most_open=1, tokens_per_minute=60),
}


class ToyCodec:
    mapped_tokens = 64

    def encode(self, text):
        return [ord(character) % 60 for character in text]

    def token_bytes(self, token):
        return "é".encode()[token % 2 : token % 2 + 1] if token > 58 else bytes([48 + token])

    def render_chat(self, messages):
        if messages[-1]["role"] != "user":
            raise TextError("the last message must come from the user")
        return "".join(message["content"] for message in messages)


class SlowBackend:
    def __init__(self, backend):
        self._backend = backend
        self.delay = 0.0
        self.identical_rows = backend.identical_rows

    def create_storage(self, *arguments):
        return self._backend.create_storage(*arguments)

    def score_batch(self, batch):
        time.sleep(self.delay)
        return self._backend.score_batch(batch)


@pytest.fixture
def slow_backend(toy_spec, toy_weights):
    return SlowBackend(open_backend("cpu-scalar", toy_spec, toy_weights))


@pytest.fixture
def engine(toy_spec, slow_backend):
    serving = ServingSettings(
        most_active=2,
        most_waiting=2,
        capacity_pages=16,
        tokens_per_page=8,
        most_new_tokens=50,
        default_new_tokens=8,
    )
    return Engine(toy_spec, slow_backend, RuntimeSettings(serving=serving), 64)


def start_server(engine, tenants=None, grace_seconds=None):
    settings = RuntimeSettings(max_prompt_bytes=4096, serving=engine._settings.serving)
    app = create_app(Service(engine, ToyCodec(), MODEL, settings), tenants)
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=0,
        log_level="error",
        timeout_graceful_shutdown=grace_seconds,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        assert thread.is_alive()
        time.sleep(0.005)
    return server, thread, server.servers[0].sockets[0].getsockname()[1]


@contextmanager
def serve(engine, tenants=None):
    server, thread, port = start_server(engine, tenants)
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=20) as connection:
        yield connection
    server.should_exit = True
    thread.join(20)
    assert not thread.is_alive()


@pytest.fixture
def client(engine):
    with serve(engine) as connection:
        yield connection


def chat(text="hello", **changes):
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 8,
    } | changes


def long_chat(client, tokens, **changes):
    for letter in "abcdefghijklmnop":
        body = chat(letter, max_tokens=tokens)
        reply = client.post("/v1/chat/completions", json=body).json()
        if reply["usage"]["completion_tokens"] == tokens:
            return body | changes
    raise AssertionError("every prompt stops early")


def events(response):
    lines = response.read().decode().split("\n\n")
    assert lines.pop() == ""
    assert all(line.startswith("data: ") for line in lines)
    return [line.removeprefix("data: ") for line in lines]


def wait_until(condition):
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.005)


def test_chat_reply_has_the_expected_shape(client):
    response = client.post("/v1/chat/completions", json=chat())
    body = response.json()
    assert response.status_code == 200
    assert body["object"] == "chat.completion"
    assert body["id"].startswith("chatcmpl-")
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["choices"][0]["message"]["content"]
    assert body["choices"][0]["finish_reason"] in ("stop", "length")
    tokens = body["usage"]
    assert tokens["prompt_tokens"] == 5
    assert tokens["total_tokens"] == 5 + tokens["completion_tokens"]


def test_stream_carries_the_same_text_as_a_whole_reply(client):
    for path, body in (
        ("/v1/chat/completions", chat(max_tokens=30)),
        ("/v1/completions", {"model": MODEL, "prompt": "hello", "max_tokens": 30}),
    ):
        whole = client.post(path, json=body).json()
        streamed = body | {"stream": True, "stream_options": {"include_usage": True}}
        with client.stream("POST", path, json=streamed) as response:
            assert response.headers["content-type"].startswith("text/event-stream")
            *parts, last = events(response)
        assert last == "[DONE]"
        parts = [json.loads(part) for part in parts]
        assert len({part["id"] for part in parts}) == 1
        counts = parts.pop()
        assert counts["choices"] == []
        assert counts["usage"] == whole["usage"]
        choices = [part["choices"][0] for part in parts]
        if "messages" in body:
            assert choices[0]["delta"] == {"role": "assistant", "content": ""}
            text = "".join(choice["delta"].get("content", "") for choice in choices)
            assert text == whole["choices"][0]["message"]["content"]
        else:
            assert "".join(choice["text"] for choice in choices) == whole["choices"][0]["text"]
        reasons = [choice["finish_reason"] for choice in choices]
        assert reasons[-1] == whole["choices"][0]["finish_reason"]
        assert not any(reasons[:-1])


def test_concurrent_requests_get_their_own_answers(client):
    texts = ["a", "quite different", "third one"]
    alone = [client.post("/v1/chat/completions", json=chat(text)).json() for text in texts]
    results = {}

    def ask(text):
        results[text] = client.post("/v1/chat/completions", json=chat(text)).json()

    threads = [threading.Thread(target=ask, args=(text,)) for text in texts]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    for text, expected in zip(texts, alone, strict=True):
        assert results[text]["choices"] == expected["choices"]


@pytest.mark.parametrize(
    ("change", "status"),
    [
        ({"model": "other"}, 404),
        ({"unknown": 1}, 400),
        ({"messages": []}, 400),
        ({"messages": [{"role": "user", "content": [{"type": "text"}]}]}, 400),
        ({"messages": [{"role": "assistant", "content": "x"}]}, 400),
        ({"temperature": 3}, 400),
        ({"temperature": "1"}, 400),
        ({"top_p": 0}, 400),
        ({"max_tokens": 0}, 400),
        ({"max_tokens": True}, 400),
        ({"max_tokens": 51}, 422),
        ({"stop": ["a"] * 5}, 400),
        ({"stop": ""}, 400),
        ({"seed": -1}, 400),
        ({"stream_options": {"include_usage": True}}, 400),
        ({"stride": {"top_p": 1}}, 400),
        ({"messages": [{"role": "user", "content": "x" * 60}]}, 422),
        ({"messages": [{"role": "user", "content": "x" * 5000}]}, 413),
    ],
)
def test_invalid_requests_get_a_json_error(client, engine, change, status):
    response = client.post("/v1/chat/completions", json=chat() | change)
    assert response.status_code == status
    assert set(response.json()["error"]) == {"type", "code", "message"}
    assert engine.counts() == (0, 0)


def test_malformed_json_and_unknown_paths(client):
    response = client.post(
        "/v1/chat/completions", content=b"{", headers={"content-type": "application/json"}
    )
    assert response.status_code == 400
    assert client.get("/v1/nothing").status_code == 404
    assert "error" in client.get("/v1/nothing").json()


def test_full_queue_returns_429_and_recovers(client, engine, slow_backend):
    body = long_chat(client, 40)
    slow_backend.delay = 0.05
    finished = []

    def ask():
        finished.append(client.post("/v1/chat/completions", json=body).status_code)

    threads = [threading.Thread(target=ask) for _ in range(4)]
    for thread in threads:
        thread.start()
    wait_until(lambda: engine.counts() == (2, 2))
    response = client.post("/v1/chat/completions", json=chat())
    assert response.status_code == 429
    assert response.headers["retry-after"] == "1"
    slow_backend.delay = 0
    for thread in threads:
        thread.join(20)
    assert finished == [200] * 4
    assert client.post("/v1/chat/completions", json=chat()).status_code == 200


@pytest.mark.parametrize("stream", [True, False])
def test_leaving_client_frees_its_memory(client, engine, slow_backend, stream):
    body = long_chat(client, 50, stream=stream)
    slow_backend.delay = 0.05

    async def leave():
        async with httpx.AsyncClient(base_url=client.base_url) as connection:
            request = asyncio.create_task(connection.post("/v1/chat/completions", json=body))
            while engine.counts()[0] == 0:
                await asyncio.sleep(0.005)
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)

    asyncio.run(leave())
    started = time.monotonic()
    wait_until(lambda: engine.counts() == (0, 0))
    assert time.monotonic() - started < 1
    assert engine.storage.usage().held_pages == 0


def test_failed_generation_is_reported(client, slow_backend, monkeypatch):
    def fail(batch):
        raise RuntimeError("device lost")

    monkeypatch.setattr(slow_backend, "score_batch", fail)
    response = client.post("/v1/chat/completions", json=chat())
    assert response.status_code == 500
    with client.stream("POST", "/v1/chat/completions", json=chat(stream=True)) as streamed:
        parts = events(streamed)
    assert json.loads(parts[-1])["error"]["code"] == "failed"
    assert "[DONE]" not in parts


def test_model_list_and_health(client, engine):
    assert client.get("/v1/models").json()["data"][0]["id"] == MODEL
    assert client.get("/livez").json() == {"status": "ok"}
    assert client.get("/readyz").json() == {"status": "ok", "active": 0, "waiting": 0}
    engine.stop()
    assert client.get("/readyz").status_code == 503
    assert client.get("/livez").status_code == 200
    assert client.post("/v1/chat/completions", json=chat()).status_code == 503


def test_usage_reports_reused_prompt_tokens(client, engine):
    text = "the same long question"
    first, second = (client.post("/v1/chat/completions", json=chat(text)).json() for _ in range(2))
    assert first["usage"]["prompt_tokens_details"] == {"cached_tokens": 0}
    assert second["usage"]["prompt_tokens_details"] == {"cached_tokens": 16}
    assert first["choices"] == second["choices"]
    assert engine.storage.usage().held_pages == 0


@pytest.fixture
def locked_client(engine):
    with serve(engine, lambda: TENANTS) as connection:
        yield connection


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "key-a"},
        {"Authorization": "Basic key-a"},
        {"Authorization": "Bearer"},
        {"Authorization": "Bearer key-c"},
        {"Authorization": f"Bearer {digest('key-a')}"},
        {"Authorization": "Bearer key-a key-b"},
        {"Authorization": b"Bearer \xff\xfe"},
        [("Authorization", "Bearer key-a"), ("Authorization", "Bearer key-b")],
    ],
)
def test_requests_without_a_valid_key_are_refused(locked_client, engine, headers):
    for method, path in (
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/completions"),
        ("GET", "/v1/models"),
        ("GET", "/missing"),
        ("GET", "/v1/livez"),
    ):
        response = locked_client.request(method, path, json=chat(), headers=headers)
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"
        assert response.json()["error"]["code"] == "invalid_api_key"
    assert engine.metrics.steps == 0


def test_refusal_comes_before_the_body_is_checked(locked_client):
    for content in (b" " * 10_000, b"{"):
        response = locked_client.post("/v1/chat/completions", content=content)
        assert response.status_code == 401


def test_each_key_only_reuses_its_own_prompts(locked_client):
    def reused(key):
        headers = {"Authorization": f"Bearer {key}"}
        body = chat("the same long question")
        reply = locked_client.post("/v1/chat/completions", json=body, headers=headers)
        assert reply.status_code == 200
        return reply.json()["usage"]["prompt_tokens_details"]["cached_tokens"]

    assert [reused(key) for key in ("key-a", "key-b", "key-a", "key-b")] == [0, 0, 16, 16]


def test_metrics_need_a_key_and_count_refusals(locked_client):
    assert locked_client.get("/metrics").status_code == 401
    response = locked_client.get("/metrics", headers={"Authorization": "Bearer key-a"})
    values = parse_metrics(response.text)
    assert values['stride_requests_refused_total{code="invalid_api_key"}'] == 1
    assert "key-a" not in response.text


def test_health_checks_need_no_key(locked_client):
    assert locked_client.get("/livez").status_code == 200
    assert locked_client.get("/readyz").status_code == 200


def test_limits_of_a_key_are_reported(locked_client, slow_backend):
    headers = {"Authorization": "Bearer key-b"}

    def send(**changes):
        body = chat("hi", **changes)
        return locked_client.post("/v1/chat/completions", json=body, headers=headers)

    assert send(max_tokens=50).status_code == 200
    never = send(messages=[{"role": "user", "content": "x" * 20}], max_tokens=50)
    assert (never.status_code, never.json()["error"]["code"]) == (422, "too_many_tokens")
    slow_backend.delay = 0.05
    body = chat("hi", stream=True)
    with locked_client.stream("POST", "/v1/chat/completions", json=body, headers=headers) as first:
        assert first.status_code == 200
        second = send(max_tokens=1)
        assert second.status_code == 429
        assert second.json()["error"]["code"] in ("too_many_open_requests", "rate_limited")
    slow_backend.delay = 0.0
    refused = [send(max_tokens=40) for _ in range(3)][-1]
    assert refused.status_code == 429
    assert refused.json()["error"]["code"] == "rate_limited"
    assert 1 <= int(refused.headers["retry-after"]) <= 60


def test_metrics_count_requests_and_tokens(client, slow_backend):
    def metrics():
        response = client.get("/metrics")
        assert response.headers["content-type"].startswith("text/plain; version=0.0.4")
        return parse_metrics(response.text)

    assert metrics()["stride_steps_total"] == 0
    replies = [
        client.post("/v1/chat/completions", json=chat("the same long question")).json()
        for _ in range(2)
    ]
    assert client.post("/v1/chat/completions", json=chat(max_tokens=51)).status_code == 422
    assert client.post("/v1/chat/completions", json=chat(max_tokens=0)).status_code == 400
    assert client.get("/missing").status_code == 404
    assert client.post("/v1/completions", content=b" " * 5000).status_code == 413
    values = metrics()
    generated = sum(reply["usage"]["completion_tokens"] for reply in replies)
    finished = sum(
        count for name, count in values.items() if name.startswith("stride_requests_finished")
    )
    assert finished == 2
    assert values['stride_tokens_total{kind="prompt"}'] == 22 + 6
    assert values['stride_tokens_total{kind="reused"}'] == 16
    assert values['stride_tokens_total{kind="generated"}'] == generated
    for code in ("too_many_tokens", "invalid_request", "http_error", "body_too_large"):
        assert values[f'stride_requests_refused_total{{code="{code}"}}'] == 1
    assert values["stride_first_token_seconds_count"] == 2
    assert values['stride_first_token_seconds_bucket{le="+Inf"}'] == 2
    assert values['stride_requests_open{state="active"}'] == 0
    assert values['stride_pages{state="held"}'] == 0
    assert values['stride_pages{state="free"}'] + values['stride_pages{state="idle"}'] == 16


def test_a_stream_can_be_cancelled_by_its_id(client, engine, slow_backend):
    body = long_chat(client, 50, stream=True)
    slow_backend.delay = 0.02
    with client.stream("POST", "/v1/chat/completions", json=body) as response:
        request_id = response.headers["x-request-id"]
        path = f"/v1/requests/{request_id}/cancel"
        wait_until(lambda: engine.counts()[0] == 1)
        with httpx.Client(base_url=client.base_url) as other:
            first = other.post(path)
        parts = events(response)
    assert first.json() == {
        "id": request_id,
        "object": "request.cancellation",
        "status": "cancelling",
    }
    assert json.loads(parts[0])["id"] == request_id
    assert json.loads(parts[-1])["error"]["code"] == "cancelled"
    assert len(parts) < 50
    assert engine.counts() == (0, 0)
    assert engine.storage.usage().held_pages == 0
    assert [client.post(path).json()["status"] for _ in range(2)] == ["cancelled"] * 2


def test_a_waiting_request_can_be_cancelled(client, engine, slow_backend):
    body = long_chat(client, 40)
    slow_backend.delay = 0.05
    running = [
        threading.Thread(target=client.post, args=("/v1/chat/completions",), kwargs={"json": body})
        for _ in range(2)
    ]
    for thread in running:
        thread.start()
    wait_until(lambda: engine.counts() == (2, 0))
    with client.stream("POST", "/v1/chat/completions", json=body | {"stream": True}) as response:
        with httpx.Client(base_url=client.base_url) as other:
            other.post(f"/v1/requests/{response.headers['x-request-id']}/cancel")
        assert json.loads(events(response)[-1])["error"]["code"] == "cancelled"
    assert engine.counts() == (2, 0)
    slow_backend.delay = 0.0
    for thread in running:
        thread.join(20)


def test_cancelling_a_finished_or_unknown_request(client):
    reply = client.post("/v1/chat/completions", json=chat())
    assert reply.headers["x-request-id"] == reply.json()["id"]
    ended = client.post(f"/v1/requests/{reply.json()['id']}/cancel")
    assert ended.json()["status"] == reply.json()["choices"][0]["finish_reason"]
    for unknown in ("chatcmpl-0", "%00", "a" * 5000, "chatcmpl-é"):
        response = client.post(f"/v1/requests/{unknown}/cancel")
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "request_not_found"


def test_a_key_cannot_cancel_or_see_another_keys_request(locked_client, engine, slow_backend):
    owner, stranger = ({"Authorization": f"Bearer key-{name}"} for name in "ab")
    slow_backend.delay = 0.02
    body = chat(stream=True, max_tokens=50)
    with locked_client.stream("POST", "/v1/chat/completions", json=body, headers=owner) as response:
        path = f"/v1/requests/{response.headers['x-request-id']}/cancel"
        with httpx.Client(base_url=locked_client.base_url) as other:
            while_open = other.post(path, headers=stranger)
            assert other.post(path).status_code == 401
        assert "error" not in json.loads(events(response)[-2])
    after = locked_client.post(path, headers=stranger)
    unknown = locked_client.post("/v1/requests/chatcmpl-0/cancel", headers=stranger)
    assert while_open.status_code == after.status_code == unknown.status_code == 404
    assert while_open.json() == after.json() == unknown.json()
    assert locked_client.post(path, headers=owner).status_code == 200


def test_only_recent_ended_requests_are_remembered():
    requests = RequestList(most_ended=2)
    for number in range(4):
        requests.add(str(number), "a", None)
        requests.end(str(number), "stop")
    assert [requests.cancel(str(number), "a") for number in range(4)] == [None, None] + ["stop"] * 2


def test_key_changes_apply_without_a_restart(engine, tmp_path):
    path = tmp_path / "keys.json"
    first = add_key(path, "ana")

    def status(connection, key):
        return connection.get("/v1/models", headers={"Authorization": f"Bearer {key}"}).status_code

    with serve(engine, KeyFile(path).tenants) as connection:
        assert status(connection, first) == 200
        second = add_key(path, "ben")
        assert status(connection, first) == status(connection, second) == 200
        path.write_text(json.dumps({"ben": digest(second)}))
        assert (status(connection, first), status(connection, second)) == (401, 200)
        path.write_text("{")
        assert (status(connection, first), status(connection, second)) == (401, 200)
        path.unlink()
        assert status(connection, second) == 200


def test_a_crashed_engine_fails_the_liveness_check(client, engine, slow_backend, monkeypatch):
    def crash(batch):
        raise TypeError("unexpected")

    monkeypatch.setattr(threading, "excepthook", lambda arguments: None)
    monkeypatch.setattr(slow_backend, "score_batch", crash)
    assert client.post("/v1/chat/completions", json=chat()).status_code == 500
    wait_until(lambda: not engine.running)
    response = client.get("/livez")
    assert response.status_code == 503
    assert response.json() == {"status": "failed"}
    assert client.get("/readyz").status_code == 503
    assert client.post("/v1/chat/completions", json=chat()).status_code == 503


def test_ten_times_the_load_is_refused_at_once_and_drains(client, engine, slow_backend):
    serving = engine._settings.serving
    offered = 10 * (serving.most_active + serving.most_waiting)
    slow_backend.delay = 0.01
    results = [None] * offered

    def ask(index):
        body = chat(f"question {index}", max_tokens=12, stream=bool(index % 2))
        started = time.monotonic()
        with client.stream("POST", "/v1/chat/completions", json=body) as response:
            if response.status_code != 200:
                response.read()
                results[index] = (response.status_code, time.monotonic() - started, response)
                return
            if body["stream"]:
                *parts, last = events(response)
                assert last == "[DONE]"
                text = "".join(
                    json.loads(part)["choices"][0]["delta"].get("content", "")
                    for part in parts
                    if json.loads(part)["choices"]
                )
            else:
                text = json.loads(response.read())["choices"][0]["message"]["content"]
            results[index] = (200, time.monotonic() - started, text)

    threads = [threading.Thread(target=ask, args=(index,)) for index in range(offered)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
        assert not thread.is_alive()
    statuses = Counter(status for status, _, _ in results)
    assert set(statuses) <= {200, 429}
    assert statuses[200] >= serving.most_active + serving.most_waiting
    assert statuses[429] >= offered // 2
    for status, seconds, response in results:
        if status == 429:
            assert response.json()["error"]["code"] == "queue_full"
            assert response.headers["Retry-After"] == "1"
            assert seconds < 1
    slow_backend.delay = 0.0
    for index, (status, _, text) in enumerate(results):
        if status == 200:
            alone = client.post(
                "/v1/chat/completions", json=chat(f"question {index}", max_tokens=12)
            )
            assert alone.json()["choices"][0]["message"]["content"] == text
    wait_until(lambda: engine.counts() == (0, 0))
    values = parse_metrics(client.get("/metrics").text)
    finished = sum(
        count for name, count in values.items() if name.startswith("stride_requests_finished")
    )
    assert finished == 2 * statuses[200]
    assert values['stride_requests_refused_total{code="queue_full"}'] == statuses[429]
    assert values['stride_pages{state="held"}'] == 0


def test_shutdown_ends_a_long_generation_within_the_grace_period(engine, slow_backend):
    slow_backend.delay = 0.1
    grace_seconds = 1
    server, thread, port = start_server(engine, grace_seconds=grace_seconds)
    received = bytearray()
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=20) as connection:
        body = chat(max_tokens=50, stream=True)
        with connection.stream("POST", "/v1/chat/completions", json=body) as response:
            chunks = response.iter_raw()
            received += next(chunks)
            started = time.monotonic()
            server.should_exit = True
            with contextlib.suppress(httpx.RemoteProtocolError):
                for chunk in chunks:
                    received += chunk
        thread.join(20)
        seconds = time.monotonic() - started
    assert not thread.is_alive()
    assert seconds < grace_seconds + 2
    assert b"[DONE]" not in received
    assert not engine.running
    assert engine.storage.usage().held_pages == 0


def test_cancelling_many_streams_at_once_leaves_the_rest_alone(client, engine, slow_backend):
    serving = engine._settings.serving
    body = long_chat(client, 50, stream=True)
    kept_body = chat("kept", max_tokens=6)
    kept_alone = client.post("/v1/chat/completions", json=kept_body).json()
    slow_backend.delay = 0.02
    cancelled = serving.most_active + serving.most_waiting - 1
    with contextlib.ExitStack() as streams:
        responses = [
            streams.enter_context(client.stream("POST", "/v1/chat/completions", json=body))
            for _ in range(cancelled)
        ]
        kept = {}
        keeping = threading.Thread(
            target=lambda: kept.update(client.post("/v1/chat/completions", json=kept_body).json())
        )
        keeping.start()
        wait_until(lambda: sum(engine.counts()) == cancelled + 1)
        paths = [f"/v1/requests/{r.headers['x-request-id']}/cancel" for r in responses]
        answers = [None] * cancelled

        def cancel(index):
            answers[index] = client.post(paths[index]).json()["status"]

        cancelling = [threading.Thread(target=cancel, args=(index,)) for index in range(cancelled)]
        for thread in cancelling:
            thread.start()
        for thread in cancelling:
            thread.join(10)
            assert not thread.is_alive()
        endings = [json.loads(events(response)[-1])["error"]["code"] for response in responses]
    keeping.join(20)
    assert answers == ["cancelling"] * cancelled
    assert endings == ["cancelled"] * cancelled
    assert kept["choices"] == kept_alone["choices"]
    wait_until(lambda: engine.counts() == (0, 0))
    assert engine.storage.usage().held_pages == 0


def test_completions_accept_token_ids(client):
    text = "hello there"
    by_text = client.post("/v1/completions", json={"model": MODEL, "prompt": text}).json()
    ids = ToyCodec().encode(text)
    by_ids = client.post("/v1/completions", json={"model": MODEL, "prompt": ids}).json()
    assert by_ids["choices"] == by_text["choices"]
    assert by_ids["usage"] == by_text["usage"] | {"prompt_tokens_details": {"cached_tokens": 8}}


@pytest.mark.parametrize("prompt", [[], [-1], [64], [1, 2.0], [1, "2"], [True]])
def test_bad_token_id_prompts_are_refused(client, engine, prompt):
    response = client.post("/v1/completions", json={"model": MODEL, "prompt": prompt})
    assert response.status_code == 400
    assert engine.counts() == (0, 0)


def test_waiting_streams_get_heartbeats(toy_spec, slow_backend):
    serving = ServingSettings(capacity_pages=16, tokens_per_page=8, heartbeat_seconds=0.05)
    engine = Engine(toy_spec, slow_backend, RuntimeSettings(serving=serving), 64)
    body = {"model": MODEL, "prompt": "hello", "max_tokens": 4, "stream": True}
    with serve(engine) as connection:
        quiet = connection.post("/v1/completions", json=body).text
        slow_backend.delay = 0.3
        with connection.stream("POST", "/v1/completions", json=body) as response:
            lines = response.read().decode().split("\n\n")
        whole = connection.post("/v1/completions", json=body | {"stream": False})
    assert lines.pop() == ""
    first_data = next(index for index, line in enumerate(lines) if line.startswith("data: "))
    assert first_data >= 3
    assert set(lines[:first_data]) == {": keep-alive"}

    def choices(parts):
        return [json.loads(part[6:]).get("choices") for part in parts if part != "data: [DONE]"]

    data = [line for line in lines if line.startswith("data: ")]
    assert choices(data) == choices(quiet.split("\n\n")[:-1])
    assert data[-1] == "data: [DONE]"
    assert whole.status_code == 200
    assert ": keep-alive" not in whole.text
