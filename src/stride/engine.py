import itertools
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from stride.config import ModelSpec
from stride.generation import masked, validate_request
from stride.runtime import Backend
from stride.sampling import SamplingSettings, choose_token
from stride.scheduler import Chunk, Scheduler
from stride.scheduler import Sequence as ScheduledSequence
from stride.settings import RuntimeSettings
from stride.text import TextStream

IDLE_SECONDS = 0.02
FinishReason = Literal["stop", "length", "cancelled", "timeout", "failed"]


class EngineStoppedError(RuntimeError):
    pass


@dataclass(frozen=True)
class Output:
    text: str
    generated_tokens: int
    finish_reason: FinishReason | None = None


@dataclass(eq=False)
class Ticket:
    number: int
    sequence: ScheduledSequence
    deliver: Callable[[Output], None]
    submitted: float
    started: bool = False
    pending_events: int = 0
    stalled_since: float | None = None
    cancelled: bool = False
    finish_reason: FinishReason | None = None


class Engine:
    def __init__(
        self,
        spec: ModelSpec,
        backend: Backend,
        settings: RuntimeSettings,
        mapped_tokens: int,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._spec = spec
        self._backend = backend
        self._settings = settings
        self._mapped_tokens = mapped_tokens
        self._clock = clock
        serving = settings.serving
        self.storage = backend.create_storage(serving.capacity_pages, serving.tokens_per_page)
        self._scheduler = Scheduler(self.storage, serving)
        self._tickets: dict[ScheduledSequence, Ticket] = {}
        self._numbers = itertools.count(1)
        self._changed = threading.Condition()
        self._stopping = False
        self._thread: threading.Thread | None = None
        self.steps = 0

    def submit(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        sampling: SamplingSettings,
        text_stream: TextStream,
        deliver: Callable[[Output], None],
    ) -> Ticket:
        validate_request(self._spec, prompt_ids, max_new_tokens, self._settings.max_sequence_tokens)
        sequence = ScheduledSequence(list(prompt_ids), max_new_tokens, sampling, text_stream)
        with self._changed:
            if self._stopping:
                raise EngineStoppedError("the engine is stopping")
            self._scheduler.submit(sequence)
            ticket = Ticket(next(self._numbers), sequence, deliver, self._clock())
            self._tickets[sequence] = ticket
            self._changed.notify()
        return ticket

    def cancel(self, ticket: Ticket) -> None:
        with self._changed:
            ticket.cancelled = True
            self._changed.notify()

    def acknowledge(self, ticket: Ticket) -> None:
        with self._changed:
            ticket.pending_events -= 1
            self._changed.notify()

    def counts(self) -> tuple[int, int]:
        with self._changed:
            return len(self._scheduler.active), len(self._scheduler.waiting)

    def _emit(self, ticket: Ticket, text: str, reason: FinishReason | None) -> None:
        if ticket.finish_reason is not None:
            return
        ticket.finish_reason = reason
        ticket.pending_events += 1
        output = Output(text, ticket.sequence.generated_tokens, reason)
        if reason is not None:
            self._scheduler.remove(ticket.sequence)
            del self._tickets[ticket.sequence]
        ticket.deliver(output)

    def _end_expired(self, now: float) -> None:
        serving = self._settings.serving
        for ticket in list(self._tickets.values()):
            waited = now - ticket.submitted
            ticket.started = ticket.started or ticket.sequence.cache is not None
            full = ticket.pending_events >= serving.most_pending_events
            if not full:
                ticket.stalled_since = None
            elif ticket.stalled_since is None:
                ticket.stalled_since = now
            ticket.sequence.paused = full
            if ticket.cancelled:
                self._emit(ticket, "", "cancelled")
            elif (
                waited > serving.request_seconds
                or (not ticket.started and waited > serving.queue_seconds)
                or (full and now - ticket.stalled_since > serving.stalled_seconds)
            ):
                self._emit(ticket, "", "timeout")

    def _advance(self, chunk: Chunk, logits) -> None:
        sequence = chunk.sequence
        finished_prompt = chunk.reaches_the_end
        sequence.fed_tokens += chunk.tokens
        ticket = self._tickets.get(sequence)
        if ticket is None or not finished_prompt:
            return
        token = choose_token(
            masked(logits, self._mapped_tokens)[0],
            sequence.history,
            sequence.sampling,
            sequence.generated_tokens,
        )
        sequence.history.append(token)
        text = sequence.text_stream.push(token)
        reason = None
        if token in self._spec.stop_ids or sequence.text_stream.stopped:
            reason = "stop"
        elif sequence.generated_tokens == sequence.max_new_tokens:
            reason = "length"
        if reason is not None:
            text += sequence.text_stream.finish()
        if text or reason:
            self._emit(ticket, text, reason)

    def step(self) -> bool:
        with self._changed:
            self._end_expired(self._clock())
            chunks = self._scheduler.plan()
        if not chunks:
            return False
        try:
            results = self._backend.score_batch([chunk.batch_item() for chunk in chunks])
        except (RuntimeError, ArithmeticError, MemoryError):
            with self._changed:
                for chunk in chunks:
                    if ticket := self._tickets.get(chunk.sequence):
                        self._emit(ticket, "", "failed")
            return True
        with self._changed:
            self.steps += 1
            for chunk, logits in zip(chunks, results, strict=True):
                self._advance(chunk, logits)
        return True

    def _end_all(self, reason: FinishReason) -> None:
        with self._changed:
            self._stopping = True
            for ticket in list(self._tickets.values()):
                self._emit(ticket, "", reason)

    def _run(self) -> None:
        try:
            while True:
                worked = self.step()
                with self._changed:
                    if self._stopping:
                        break
                    if not worked:
                        self._changed.wait(IDLE_SECONDS if self._tickets else None)
        except BaseException:
            self._end_all("failed")
            raise
        self._end_all("cancelled")

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="stride-engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._changed:
            self._stopping = True
            self._changed.notify()
        if self._thread is not None:
            self._thread.join()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stopping
