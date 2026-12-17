import argparse
import asyncio
import json
import math
import sys
import time
import uuid
from collections import Counter, OrderedDict
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from stride.config import load_spec
from stride.engine import Engine, EngineStoppedError, FinishReason, Output, Ticket
from stride.generation import RequestError
from stride.keys import KeyFile, add_key, digest
from stride.manifest import WEIGHTS_NAME, verify_snapshot
from stride.runtime import BACKENDS, open_backend, read_weights
from stride.sampling import SamplingSettings
from stride.scheduler import QueueFullError, TenantQueueFullError
from stride.settings import RuntimeSettings, load_settings
from stride.tenants import ANONYMOUS, RateLimitError, Tenant
from stride.text import TextCodec, TextError, TextStream

LOOPBACK = "127.0.0.1"
OPEN_PATHS = ("/livez", "/readyz")
MOST_MESSAGES = 128
MOST_STOP_STRINGS = 4
MOST_STOP_BYTES = 128
MOST_TOKENIZERS = 2
MOST_ENDED_REQUESTS = 1024
SERVING_BACKENDS = tuple(name for name in BACKENDS if name != "numpy")
HEARTBEAT = ": keep-alive\n\n"
STATUS_BY_REASON = {"timeout": 504, "failed": 500, "cancelled": 503}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChatMessage(Strict):
    role: Literal["system", "user", "assistant"]
    content: StrictStr


class StreamOptions(Strict):
    include_usage: StrictBool = False


class StrideOptions(Strict):
    top_k: Annotated[StrictInt, Field(ge=0)] = 0
    min_p: Annotated[StrictFloat | StrictInt, Field(ge=0, le=1)] = 0.0
    repetition_penalty: Annotated[StrictFloat | StrictInt, Field(gt=0, le=2)] = 1.0


class GenerationBody(Strict):
    model: StrictStr
    max_tokens: Annotated[StrictInt, Field(ge=1)] | None = None
    temperature: Annotated[StrictFloat | StrictInt, Field(ge=0, le=2)] = 0.0
    top_p: Annotated[StrictFloat | StrictInt, Field(gt=0, le=1)] = 1.0
    seed: Annotated[StrictInt, Field(ge=0, lt=1 << 64)] = 0
    stop: StrictStr | list[StrictStr] | None = None
    stream: StrictBool = False
    stream_options: StreamOptions | None = None
    stride: StrideOptions = StrideOptions()


class ChatBody(GenerationBody):
    messages: Annotated[list[ChatMessage], Field(min_length=1, max_length=MOST_MESSAGES)]


class CompletionBody(GenerationBody):
    prompt: StrictStr | Annotated[list[StrictInt], Field(min_length=1)]


class ApiError(Exception):
    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        retry_seconds: int | None = None,
        needs_key: bool = False,
    ):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.retry_seconds = retry_seconds
        self.needs_key = needs_key


def error_body(status: int, code: str, message: str) -> dict:
    kind = "invalid_request_error" if status < 500 and status != 429 else "server_error"
    return {"error": {"type": kind, "code": code, "message": message}}


def error_response(error: ApiError) -> JSONResponse:
    headers = {} if error.retry_seconds is None else {"Retry-After": str(error.retry_seconds)}
    if error.needs_key:
        headers["WWW-Authenticate"] = "Bearer"
    return JSONResponse(error_body(error.status, error.code, error.message), error.status, headers)


class KeyCheck:
    def __init__(
        self, app: ASGIApp, tenants: Callable[[], dict[str, Tenant]], refused: Counter[str]
    ):
        self._app = app
        self._refused = refused
        self._tenants = tenants

    def find_tenant(self, scope: Scope) -> Tenant | None:
        values = [value for name, value in scope["headers"] if name == b"authorization"]
        if len(values) != 1:
            return None
        scheme, _, key = values[0].decode("latin-1").partition(" ")
        return self._tenants().get(digest(key.strip())) if scheme.lower() == "bearer" else None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"] not in OPEN_PATHS:
            tenant = self.find_tenant(scope)
            if tenant is None:
                error = ApiError(
                    401, "invalid_api_key", "a valid API key is needed", needs_key=True
                )
                self._refused[error.code] += 1
                await error_response(error)(scope, receive, send)
                return
            scope.setdefault("state", {})["tenant"] = tenant
        await self._app(scope, receive, send)


class BodyLimit:
    def __init__(self, app: ASGIApp, most_bytes: int, refused: Counter[str]):
        self._app = app
        self._refused = refused
        self._most_bytes = most_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        body = bytearray()
        more = True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body += message.get("body", b"")
            more = message.get("more_body", False)
            if len(body) > self._most_bytes:
                error = ApiError(413, "body_too_large", f"body exceeds {self._most_bytes} bytes")
                self._refused[error.code] += 1
                await error_response(error)(scope, receive, send)
                return
        delivered = False

        async def replay() -> Message:
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self._app(scope, replay, send)


def stop_strings(stop: str | list[str] | None) -> tuple[str, ...]:
    strings = (stop,) if isinstance(stop, str) else tuple(stop or ())
    if len(strings) > MOST_STOP_STRINGS:
        raise ApiError(400, "invalid_stop", f"at most {MOST_STOP_STRINGS} stop strings")
    if any(not 0 < len(text.encode("utf-8", "replace")) <= MOST_STOP_BYTES for text in strings):
        raise ApiError(400, "invalid_stop", f"stop strings need 1 to {MOST_STOP_BYTES} bytes")
    return strings


class Generation:
    def __init__(self, engine: Engine, prompt_tokens: int, ended: Callable[[FinishReason], None]):
        self._engine = engine
        self._loop = asyncio.get_running_loop()
        self._outputs: asyncio.Queue[Output] = asyncio.Queue()
        self._ended = ended
        self.prompt_tokens = prompt_tokens
        self.ticket: Ticket | None = None

    def deliver(self, output: Output) -> None:
        if not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._receive, output)

    def _receive(self, output: Output) -> None:
        if output.finish_reason is not None:
            self._ended(output.finish_reason)
        self._outputs.put_nowait(output)

    async def outputs(self, heartbeat_seconds: float | None = None) -> AsyncIterator[Output | None]:
        getting: asyncio.Future[Output] | None = None
        try:
            while True:
                getting = getting or asyncio.ensure_future(self._outputs.get())
                done, _ = await asyncio.wait((getting,), timeout=heartbeat_seconds)
                if not done:
                    yield None
                    continue
                output = getting.result()
                getting = None
                yield output
                self._engine.acknowledge(self.ticket)
                if output.finish_reason is not None:
                    return
        finally:
            if getting is not None:
                getting.cancel()

    def cancel(self) -> None:
        self._engine.cancel(self.ticket)


class RequestList:
    def __init__(self, most_ended: int):
        self._most_ended = most_ended
        self._open: dict[str, tuple[str, Generation]] = {}
        self._ended: OrderedDict[str, tuple[str, FinishReason]] = OrderedDict()

    def add(self, request_id: str, owner: str, generation: Generation) -> None:
        self._open[request_id] = (owner, generation)

    def end(self, request_id: str, reason: FinishReason) -> None:
        owner, _ = self._open.pop(request_id)
        self._ended[request_id] = (owner, reason)
        if len(self._ended) > self._most_ended:
            self._ended.popitem(last=False)

    def cancel(self, request_id: str, owner: str) -> str | None:
        open_owner, generation = self._open.get(request_id, (None, None))
        if generation is not None and open_owner == owner:
            generation.cancel()
            return "cancelling"
        ended_owner, reason = self._ended.get(request_id, (None, None))
        return reason if ended_owner == owner else None


class Service:
    def __init__(self, engine: Engine, codec: TextCodec, model: str, settings: RuntimeSettings):
        self.engine = engine
        self.codec = codec
        self.model = model
        self.settings = settings
        self.refused: Counter[str] = Counter()
        self.requests = RequestList(MOST_ENDED_REQUESTS)
        self._tokenizers = asyncio.Semaphore(MOST_TOKENIZERS)

    async def start(
        self,
        request_id: str,
        body: GenerationBody,
        text: str | list[dict] | list[int],
        tenant: Tenant,
    ) -> Generation:
        if body.model != self.model:
            raise ApiError(404, "model_not_found", f"this server only has {self.model}")
        serving = self.settings.serving
        max_tokens = body.max_tokens or serving.default_new_tokens
        if max_tokens > serving.most_new_tokens:
            raise ApiError(422, "too_many_tokens", f"max_tokens exceeds {serving.most_new_tokens}")
        if body.stream_options is not None and not body.stream:
            raise ApiError(400, "invalid_request", "stream_options needs stream")
        stops = stop_strings(body.stop)
        sampling = SamplingSettings(
            temperature=float(body.temperature),
            top_k=body.stride.top_k,
            min_p=float(body.stride.min_p),
            top_p=float(body.top_p),
            repetition_penalty=float(body.stride.repetition_penalty),
            seed=body.seed,
        )

        def encode() -> list[int]:
            if isinstance(text, str):
                return self.codec.encode(text)
            if all(isinstance(item, int) for item in text):
                if not all(0 <= item < self.codec.mapped_tokens for item in text):
                    raise TextError("the prompt has a token ID the tokenizer does not have")
                return list(text)
            return self.codec.encode(self.codec.render_chat(text))

        try:
            async with self._tokenizers:
                prompt_ids = await asyncio.to_thread(encode)
            generation = Generation(
                self.engine, len(prompt_ids), lambda reason: self.requests.end(request_id, reason)
            )
            generation.ticket = self.engine.submit(
                prompt_ids,
                max_tokens,
                sampling,
                TextStream(self.codec, stops),
                generation.deliver,
                tenant,
            )
            self.requests.add(request_id, tenant.name, generation)
        except TextError as error:
            raise ApiError(400, "invalid_text", str(error)) from error
        except TenantQueueFullError as error:
            raise ApiError(429, "too_many_open_requests", str(error), retry_seconds=1) from error
        except RateLimitError as error:
            raise ApiError(429, "rate_limited", str(error), error.retry_seconds) from error
        except QueueFullError as error:
            raise ApiError(429, "queue_full", str(error), retry_seconds=1) from error
        except EngineStoppedError as error:
            raise ApiError(503, "stopping", str(error)) from error
        except (RequestError, ValueError) as error:
            raise ApiError(422, "too_many_tokens", str(error)) from error
        return generation


def usage(generation: Generation, output: Output) -> dict:
    return {
        "prompt_tokens": generation.prompt_tokens,
        "completion_tokens": output.generated_tokens,
        "total_tokens": generation.prompt_tokens + output.generated_tokens,
        "prompt_tokens_details": {"cached_tokens": output.reused_tokens},
    }


def server_event(content: dict) -> str:
    return f"data: {json.dumps(content, ensure_ascii=False, separators=(',', ':'))}\n\n"


class ReplyFormat:
    def __init__(self, chat: bool, model: str):
        self._chat = chat
        self.request_id = f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex}"
        self._identity = {
            "id": self.request_id,
            "object": "chat.completion" if chat else "text_completion",
            "created": int(time.time()),
            "model": model,
        }

    def whole(self, text: str, reason: str, counts: dict) -> dict:
        content = (
            {"message": {"role": "assistant", "content": text}} if self._chat else {"text": text}
        )
        choice = {"index": 0, **content, "logprobs": None, "finish_reason": reason}
        return {**self._identity, "choices": [choice], "usage": counts}

    def part(self, choices: list[dict], counts: dict | None = None) -> dict:
        kind = "chat.completion.chunk" if self._chat else "text_completion"
        content = {**self._identity, "object": kind, "choices": choices}
        return content if counts is None else {**content, "usage": counts}

    def opening(self) -> list[dict]:
        if not self._chat:
            return []
        delta = {"role": "assistant", "content": ""}
        return [self.part([{"index": 0, "delta": delta, "finish_reason": None}])]

    def delta(self, text: str, reason: str | None) -> dict:
        if self._chat:
            content = {"delta": {"content": text} if text else {}}
        else:
            content = {"text": text}
        return self.part([{"index": 0, **content, "finish_reason": reason}])


async def stream_reply(
    generation: Generation, reply: ReplyFormat, include_usage: bool, heartbeat_seconds: float
) -> AsyncIterator[str]:
    try:
        for content in reply.opening():
            yield server_event(content)
        async for output in generation.outputs(heartbeat_seconds):
            if output is None:
                yield HEARTBEAT
                continue
            if output.finish_reason in STATUS_BY_REASON:
                status = STATUS_BY_REASON[output.finish_reason]
                yield server_event(
                    error_body(status, output.finish_reason, "generation did not finish")
                )
                return
            if output.text:
                yield server_event(reply.delta(output.text, None))
            if output.finish_reason is not None:
                yield server_event(reply.delta("", output.finish_reason))
                if include_usage:
                    yield server_event(reply.part([], usage(generation, output)))
        yield "data: [DONE]\n\n"
    finally:
        generation.cancel()


async def whole_reply(request: Request, generation: Generation, reply: ReplyFormat) -> dict:
    async def collect() -> dict:
        text = []
        async for output in generation.outputs():
            text.append(output.text)
            if output.finish_reason in STATUS_BY_REASON:
                raise ApiError(
                    STATUS_BY_REASON[output.finish_reason],
                    output.finish_reason,
                    "generation did not finish",
                )
            if output.finish_reason is not None:
                return reply.whole("".join(text), output.finish_reason, usage(generation, output))
        raise ApiError(500, "failed", "generation did not finish")

    async def wait_for_disconnect() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    collecting = asyncio.create_task(collect())
    leaving = asyncio.create_task(wait_for_disconnect())
    try:
        await asyncio.wait((collecting, leaving), return_when=asyncio.FIRST_COMPLETED)
        if not collecting.done():
            raise ApiError(499, "disconnected", "the client left")
        return collecting.result()
    finally:
        generation.cancel()
        for task in (collecting, leaving):
            task.cancel()
        await asyncio.gather(collecting, leaving, return_exceptions=True)


def create_app(service: Service, tenants: Callable[[], dict[str, Tenant]] | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        service.engine.start()
        try:
            yield
        finally:
            await asyncio.to_thread(service.engine.stop)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        BodyLimit, most_bytes=service.settings.max_prompt_bytes, refused=service.refused
    )
    if tenants is not None:
        app.add_middleware(KeyCheck, tenants=tenants, refused=service.refused)

    @app.exception_handler(ApiError)
    async def api_error(request: Request, error: ApiError) -> JSONResponse:
        service.refused[error.code] += 1
        return error_response(error)

    @app.exception_handler(RequestValidationError)
    async def invalid_body(request: Request, error: RequestValidationError) -> JSONResponse:
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"][1:]) or "body"
        return await api_error(
            request, ApiError(400, "invalid_request", f"{where}: {first['msg']}")
        )

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, error: HTTPException) -> JSONResponse:
        return await api_error(
            request, ApiError(error.status_code, "http_error", str(error.detail))
        )

    def tenant_of(request: Request) -> Tenant:
        return getattr(request.state, "tenant", ANONYMOUS)

    async def respond(
        request: Request, body: GenerationBody, text: str | list[dict] | list[int], chat: bool
    ):
        reply = ReplyFormat(chat, service.model)
        generation = await service.start(reply.request_id, body, text, tenant_of(request))
        headers = {"X-Request-Id": reply.request_id}
        if not body.stream:
            return JSONResponse(await whole_reply(request, generation, reply), headers=headers)
        include_usage = body.stream_options is not None and body.stream_options.include_usage
        return StreamingResponse(
            stream_reply(
                generation, reply, include_usage, service.settings.serving.heartbeat_seconds
            ),
            media_type="text/event-stream",
            headers=headers | {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request, body: ChatBody):
        messages = [message.model_dump() for message in body.messages]
        return await respond(request, body, messages, True)

    @app.post("/v1/completions")
    async def completions(request: Request, body: CompletionBody):
        return await respond(request, body, body.prompt, False)

    @app.post("/v1/requests/{request_id}/cancel")
    async def cancel(request: Request, request_id: str) -> dict:
        status = service.requests.cancel(request_id, tenant_of(request).name)
        if status is None:
            raise ApiError(404, "request_not_found", "no such request")
        return {"id": request_id, "object": "request.cancellation", "status": status}

    @app.get("/v1/models")
    async def models() -> dict:
        entry = {"id": service.model, "object": "model", "created": 0, "owned_by": "stride"}
        return {"object": "list", "data": [entry]}

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        return PlainTextResponse(
            service.engine.describe(service.refused), media_type="text/plain; version=0.0.4"
        )

    @app.get("/livez")
    async def alive() -> JSONResponse:
        if service.engine.failed:
            return JSONResponse({"status": "failed"}, 503)
        return JSONResponse({"status": "ok"})

    @app.get("/readyz")
    async def ready() -> JSONResponse:
        if not service.engine.running:
            return JSONResponse({"status": "stopped"}, 503)
        active, waiting = service.engine.counts()
        return JSONResponse({"status": "ok", "active": active, "waiting": waiting})

    return app


def main() -> int:
    parser = argparse.ArgumentParser(prog="stride-serve")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--keys", type=Path, help="file of names and key digests")
    parser.add_argument("--new-key", metavar="NAME", help="add a key to --keys, print it and exit")
    parser.add_argument("--backend", choices=SERVING_BACKENDS, default="metal-int8")
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--port", type=int, default=8000)
    arguments = parser.parse_args()
    if arguments.new_key is not None:
        if arguments.keys is None:
            parser.error("--new-key needs --keys")
        try:
            print(add_key(arguments.keys, arguments.new_key))
        except (OSError, ValueError) as error:
            print(f"cannot add the key: {error}", file=sys.stderr)
            return 2
        return 0
    if arguments.manifest is None:
        parser.error("--manifest is needed to serve")
    try:
        tenants = None if arguments.keys is None else KeyFile(arguments.keys).tenants
        settings = load_settings(arguments.settings)
        directory = verify_snapshot(arguments.manifest)
        spec = load_spec(directory)
        codec = TextCodec(directory)
        weights = read_weights(arguments.backend, directory / WEIGHTS_NAME, spec)
        backend = open_backend(arguments.backend, spec, weights, settings.gpu)
        del weights
        engine = Engine(spec, backend, settings, codec.mapped_tokens)
    except (OSError, ValueError, RuntimeError, MemoryError) as error:
        print(f"cannot start: {error}", file=sys.stderr)
        return 2
    service = Service(engine, codec, arguments.model_name or directory.name, settings)
    uvicorn.run(
        create_app(service, tenants),
        host=LOOPBACK,
        port=arguments.port,
        log_level="warning",
        timeout_graceful_shutdown=math.ceil(settings.serving.stalled_seconds),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
