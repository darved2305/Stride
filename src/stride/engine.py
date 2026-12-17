import itertools
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

import numpy as np

from stride.config import ModelSpec
from stride.generation import masked, validate_request
from stride.metrics import EngineMetrics, render_metrics
from stride.runtime import Backend
from stride.sampling import SamplingSettings, choose_token
from stride.scheduler import Chunk, Scheduler
from stride.scheduler import Sequence as ScheduledSequence
from stride.settings import RuntimeSettings
from stride.tenants import ANONYMOUS, Tenant, TokenBudget
from stride.text import TextStream

IDLE_SECONDS = 0.02
EXPIRY_SECONDS = 1.0
FinishReason = Literal["stop", "length", "cancelled", "timeout", "failed"]


class EngineStoppedError(RuntimeError):
    pass


@dataclass(frozen=True)
class Output:
    text: str
    generated_tokens: int
    reused_tokens: int = 0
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
        self.failed = False
        self._next_expiry = 0.0
        self._budgets: dict[str, TokenBudget] = {}
        self.metrics = EngineMetrics()
        self._samplers = ThreadPoolExecutor(serving.sampling_threads, "stride-sampler")

    def submit(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        sampling: SamplingSettings,
        text_stream: TextStream,
        deliver: Callable[[Output], None],
        tenant: Tenant = ANONYMOUS,
    ) -> Ticket:
        validate_request(self._spec, prompt_ids, max_new_tokens, self._settings.max_sequence_tokens)
        sequence = ScheduledSequence(
            list(prompt_ids), max_new_tokens, sampling, text_stream, tenant
        )
        with self._changed:
            if self._stopping:
                raise EngineStoppedError("the engine is stopping")
            now = self._clock()
            budget = self._budget(tenant, now)
            most_tokens = len(prompt_ids) + max_new_tokens
            if budget is not None:
                budget.take(most_tokens, now)
            try:
                self._scheduler.submit(sequence)
            except (RuntimeError, ValueError):
                if budget is not None:
                    budget.give_back(most_tokens, now)
                raise
            ticket = Ticket(next(self._numbers), sequence, deliver, now)
            self._tickets[sequence] = ticket
            self._changed.notify()
        return ticket

    def _budget(self, tenant: Tenant, now: float) -> TokenBudget | None:
        if tenant.tokens_per_minute is None:
            return None
        if tenant.name not in self._budgets:
            self._budgets[tenant.name] = TokenBudget(tenant.tokens_per_minute, now)
        budget = self._budgets[tenant.name]
        budget.change_rate(tenant.tokens_per_minute, now)
        return budget

    def _return_unused_tokens(self, sequence: ScheduledSequence) -> None:
        now = self._clock()
        budget = self._budgets.get(sequence.tenant.name)
        if budget is not None and sequence.tenant.tokens_per_minute is not None:
            unread = 0 if sequence.fed_tokens else sequence.prompt_tokens
            budget.give_back(unread + sequence.max_new_tokens - sequence.generated_tokens, now)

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

    def describe(self, refused: Counter[str]) -> str:
        with self._changed:
            active, waiting = len(self._scheduler.active), len(self._scheduler.waiting)
            return render_metrics(self.metrics, refused, active, waiting, self.storage.usage())

    def _emit(self, ticket: Ticket, text: str, reason: FinishReason | None) -> None:
        if ticket.finish_reason is not None:
            return
        ticket.finish_reason = reason
        ticket.pending_events += 1
        sequence = ticket.sequence
        output = Output(text, sequence.generated_tokens, sequence.reused_tokens, reason)
        if reason is not None:
            self._return_unused_tokens(sequence)
            self.metrics.finished[reason] += 1
            self._scheduler.remove(sequence)
            del self._tickets[sequence]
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

    def _choose(self, chunk: Chunk, logits: np.ndarray) -> int | None:
        if not chunk.reaches_the_end:
            return None
        sequence = chunk.sequence
        return choose_token(
            masked(logits, self._mapped_tokens)[0],
            sequence.history,
            sequence.sampling,
            sequence.generated_tokens,
        )

    def _choose_all(self, chunks: list[Chunk], results: list[np.ndarray]) -> list[int | None]:
        sampled = sum(
            chunk.reaches_the_end and chunk.sequence.sampling.temperature > 0 for chunk in chunks
        )
        run = self._samplers.map if sampled > 1 else map
        return list(run(self._choose, chunks, results))

    def _advance(self, chunk: Chunk, token: int | None) -> None:
        sequence = chunk.sequence
        self._scheduler.charge(chunk)
        if not sequence.generated_tokens:
            self.metrics.tokens["prompt"] += chunk.tokens
            if sequence.fed_tokens == sequence.reused_tokens:
                self.metrics.tokens["reused"] += sequence.reused_tokens
        sequence.fed_tokens += chunk.tokens
        ticket = self._tickets.get(sequence)
        if ticket is None:
            return
        sequence.cache.publish()
        if token is None:
            return
        sequence.history.append(token)
        self.metrics.tokens["generated"] += 1
        if sequence.generated_tokens == 1:
            self.metrics.first_token.add(self._clock() - ticket.submitted)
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

    def _drop_old_prefixes(self, now: float) -> None:
        if now >= self._next_expiry:
            serving = self._settings.serving
            self.storage.drop_idle(serving.prefix_idle_seconds)
            for scope, pages in self.storage.idle_pages_by_scope().items():
                if scope and pages > serving.most_idle_pages_per_tenant:
                    self.storage.trim_scope(scope, serving.most_idle_pages_per_tenant)
            self._next_expiry = now + min(EXPIRY_SECONDS, serving.prefix_idle_seconds)

    def _seconds_until_work(self) -> float | None:
        if self._tickets:
            return IDLE_SECONDS
        if self.storage.usage().idle_pages:
            return min(self._settings.serving.prefix_idle_seconds, threading.TIMEOUT_MAX)
        return None

    def step(self) -> bool:
        with self._changed:
            now = self._clock()
            self._end_expired(now)
            self._drop_old_prefixes(now)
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
        tokens = self._choose_all(chunks, results)
        with self._changed:
            self.metrics.steps += 1
            for chunk, token in zip(chunks, tokens, strict=True):
                self._advance(chunk, token)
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
                        self._changed.wait(self._seconds_until_work())
        except BaseException:
            self.failed = True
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
        self._samplers.shutdown()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stopping
