import asyncio
import json
import socket
import threading
import time

import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, PlainTextResponse, StreamingResponse
from starlette.routing import Route

from bench import client
from stride.engine import Engine
from stride.runtime import open_backend
from stride.server import Service, create_app
from stride.settings import RuntimeSettings, ServingSettings

MODEL = "toy"


def chunk(text=None, reason=None, role=False):
    delta = {"role": "assistant", "content": ""} if role else {}
    if text:
        delta["content"] = text
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}


def usage(prompt, completion, cached=0):
    counts = {"prompt_tokens": prompt, "completion_tokens": completion}
    return {"choices": [], "usage": counts | {"prompt_tokens_details": {"cached_tokens": cached}}}


class FakeServer:
    def __init__(self):
        self.sent = {}
        app = Starlette(routes=[Route("/v1/{name:path}", self.reply, methods=["POST"])])
        self._server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=0, log_level="critical")
        )
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def __enter__(self):
        self._thread.start()
        while not self._server.started:
            time.sleep(0.005)
        self.url = f"http://127.0.0.1:{self._server.servers[0].sockets[0].getsockname()[1]}"
        return self

    def __exit__(self, *details):
        self._server.should_exit = True
        self._thread.join(20)

    async def reply(self, request):
        script = (await request.json())["script"]
        if script.get("status", 200) != 200:
            if script.get("plain"):
                return PlainTextResponse("broken", script["status"])
            error = {"error": {"code": script["code"], "message": "no"}}
            return JSONResponse(error, script["status"], headers={"Retry-After": "1"})
        times = self.sent.setdefault(script["name"], [])

        async def events():
            for delay, data in script["events"]:
                await asyncio.sleep(delay)
                times.append(time.perf_counter())
                yield f"data: {data if isinstance(data, str) else json.dumps(data)}\n\n"
            if script.get("break"):
                raise RuntimeError("connection lost")

        return StreamingResponse(events(), media_type="text/event-stream")


def arrival(number, seconds, script, path="/v1/chat/completions"):
    body = {"model": MODEL, "stream": True, "script": script}
    return client.Arrival(number, seconds, path, body)


SCRIPTS = [
    {
        "name": "normal",
        "events": [
            [0.0, chunk(role=True)],
            [0.1, chunk("a")],
            [0.02, chunk("b")],
            [0.2, chunk("c")],
            [0.0, chunk(reason="length")],
            [0.0, usage(5, 3, 2)],
            [0.0, "[DONE]"],
        ],
    },
    {"name": "busy", "status": 429, "code": "queue_full"},
    {"name": "plain", "status": 500, "plain": True},
    {
        "name": "error event",
        "events": [[0.0, chunk(role=True)], [0.01, chunk("a")], [0.01, {"error": {"code": "x"}}]],
    },
    {"name": "no done", "events": [[0.0, chunk(role=True)], [0.01, chunk("a")]]},
    {"name": "broken", "events": [[0.0, chunk(role=True)], [0.01, chunk("a")]], "break": True},
    {"name": "bad event", "events": [[0.0, chunk(role=True)], [0.01, "{not json"]]},
    {
        "name": "slow",
        "events": [[0.0, chunk(role=True)], [1.5, chunk("z", "stop")], [0.0, "[DONE]"]],
    },
]


def test_records_match_what_a_scripted_server_sent():
    arrivals = [arrival(index, index * 0.05, script) for index, script in enumerate(SCRIPTS)]
    arrivals += [
        arrival(len(SCRIPTS) + index, 0.5 + index * 0.05, SCRIPTS[0] | {"name": f"late {index}"})
        for index in range(10)
    ]
    with FakeServer() as fake:
        records = asyncio.run(client.run(fake.url, arrivals, 10))
    by_name = {arrival.body["script"]["name"]: record for arrival, record in zip(arrivals, records)}
    assert [record.number for record in records] == list(range(len(arrivals)))
    assert all(record.times_in_order() for record in records)
    assert all(record.sent_seconds - record.planned_seconds < 0.05 for record in records)
    normal = by_name["normal"]
    assert normal.succeeded
    assert normal.status == 200
    assert normal.finish_reason == "length"
    assert (normal.prompt_tokens, normal.completion_tokens, normal.cached_tokens) == (5, 3, 2)
    assert len(normal.content_seconds) == 3
    assert normal.first_content_seconds - normal.first_event_seconds >= 0.09
    assert client.chunk_gaps(normal) == pytest.approx([0.02, 0.2], abs=0.015)
    assert not by_name["busy"].succeeded
    assert (by_name["busy"].status, by_name["busy"].error) == (429, "queue_full")
    assert by_name["busy"].first_content_seconds is None
    assert by_name["plain"].error == "status 500"
    assert by_name["error event"].error == "x"
    assert by_name["no done"].error == "cut off"
    assert by_name["broken"].error == "RemoteProtocolError"
    assert by_name["bad event"].error == "bad event"
    assert by_name["slow"].succeeded
    assert by_name["slow"].finish_seconds - by_name["slow"].sent_seconds >= 1.5


def test_client_gaps_follow_the_server_send_times():
    with FakeServer() as fake:
        records = asyncio.run(client.run(fake.url, [arrival(0, 0.0, SCRIPTS[0])], 10))
    sent = fake.sent["normal"]
    client_gaps = client.chunk_gaps(records[0])
    server_gaps = [sent[2] - sent[1], sent[3] - sent[2]]
    assert client_gaps == pytest.approx(server_gaps, abs=0.01)
    first_wait = records[0].first_content_seconds - records[0].first_event_seconds
    assert first_wait == pytest.approx(sent[1] - sent[0], abs=0.01)


def test_every_arrival_is_recorded_when_nobody_listens():
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        port = closed.getsockname()[1]
    arrivals = [arrival(index, index * 0.01, SCRIPTS[0]) for index in range(5)]
    records = asyncio.run(client.run(f"http://127.0.0.1:{port}", arrivals, 2))
    assert [record.error for record in records] == ["ConnectError"] * 5
    summary = client.summarize(records, 2.0, 0.15)
    assert summary["planned"] == summary["sent"] == 5
    assert summary["succeeded"] == 0
    assert summary["errors"] == {"ConnectError": 5}
    assert summary["first_token_seconds"]["count"] == 0
    assert summary["within_limits_share"] == 0


def test_summary_counts_only_requests_within_both_limits():
    def record(number, first, gaps, reason="length", error=None):
        content = [first]
        for gap in gaps:
            content.append(content[-1] + gap)
        return client.Record(
            number,
            float(number),
            sent_seconds=float(number),
            status=200,
            error=error,
            first_event_seconds=float(number),
            content_seconds=[number + value for value in content],
            finish_seconds=number + content[-1],
            finish_reason=reason,
            completion_tokens=len(content),
        )

    records = [
        record(0, 0.5, [0.05, 0.05]),
        record(1, 2.5, [0.05]),
        record(2, 0.5, [0.05, 0.4]),
        record(3, 0.5, [], error="cancelled"),
        record(4, 0.1, []),
    ]
    summary = client.summarize(records, 2.0, 0.15)
    assert summary["succeeded"] == 4
    assert summary["within_limits"] == 2
    assert summary["within_limits_share"] == pytest.approx(2 / 5)
    assert summary["errors"] == {"cancelled": 1}
    assert summary["first_token_seconds"]["count"] == 4
    assert summary["first_token_seconds"]["p50"] == pytest.approx(0.5)
    assert summary["chunk_gap_seconds"]["count"] == 5
    assert summary["seconds_per_token"]["p50"] == pytest.approx(0.05)
    assert summary["goodput_per_second"] == pytest.approx(2 / 4.1)
    json.dumps(summary)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ({"seconds": 0, "path": "/v1/other", "body": {"stream": True}}, "unknown path"),
        ({"seconds": -1, "path": "/v1/completions", "body": {"stream": True}}, "invalid time"),
        ({"seconds": 0, "path": "/v1/completions", "body": {}}, "must ask for a stream"),
    ],
)
def test_bad_arrivals_are_refused(tmp_path, line, message):
    path = tmp_path / "arrivals.jsonl"
    path.write_text(json.dumps(line) + "\n")
    with pytest.raises(ValueError, match=message):
        client.read_arrivals(path)


def test_unsorted_arrivals_are_refused(tmp_path):
    path = tmp_path / "arrivals.jsonl"
    lines = [{"seconds": t, "path": "/v1/completions", "body": {"stream": True}} for t in (1, 0)]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    with pytest.raises(ValueError, match="sorted"):
        client.read_arrivals(path)


def test_client_against_the_real_server(toy_spec, toy_weights):
    backend = open_backend("cpu-scalar", toy_spec, toy_weights)
    serving = ServingSettings(
        capacity_pages=48, tokens_per_page=8, most_new_tokens=24, default_new_tokens=8
    )
    settings = RuntimeSettings(serving=serving)
    engine = Engine(toy_spec, backend, settings, 64)

    class Codec:
        mapped_tokens = 64

        def token_bytes(self, token):
            return bytes([48 + token])

    app = create_app(Service(engine, Codec(), MODEL, settings))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.005)
    url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    prompts = [[1, 2, 3, 4, 5, 6, 7, 8, 9, index] for index in range(12)]
    arrivals = [
        client.Arrival(
            index,
            index * 0.02,
            "/v1/completions",
            {
                "model": MODEL,
                "prompt": prompt,
                "max_tokens": 6,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        for index, prompt in enumerate(prompts)
    ]
    try:
        records = asyncio.run(client.run(url, arrivals, 20))
    finally:
        server.should_exit = True
        thread.join(20)
    assert all(record.succeeded for record in records)
    assert all(record.times_in_order() for record in records)
    assert all(record.prompt_tokens == 10 for record in records)
    assert sum(record.cached_tokens for record in records) > 0
    assert all(len(record.content_seconds) <= record.completion_tokens for record in records)
    summary = client.summarize(records, 2.0, 0.15)
    assert summary["succeeded"] == summary["planned"] == 12


def test_command_line_writes_every_record(tmp_path, monkeypatch, capsys):
    path = tmp_path / "arrivals.jsonl"
    lines = [
        {"seconds": index * 0.02, "path": "/v1/chat/completions", "body": arrival(0, 0, s).body}
        for index, s in enumerate(SCRIPTS[:3])
    ]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    out = tmp_path / "result.json"
    with FakeServer() as fake:
        arguments = ["client", "--url", fake.url, "--arrivals", str(path), "--out", str(out)]
        monkeypatch.setattr("sys.argv", arguments)
        assert client.main() == 0
    result = json.loads(out.read_text())
    assert len(result["records"]) == 3
    assert result["summary"]["succeeded"] == 1
    assert result["manifest"]["arrivals_sha256"]
    assert json.loads(capsys.readouterr().out) == result["summary"]
    monkeypatch.setattr(
        "sys.argv", ["client", "--url", fake.url, "--arrivals", str(out), "--out", str(out)]
    )
    assert client.main() == 2
