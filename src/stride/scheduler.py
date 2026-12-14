from collections import deque
from dataclasses import dataclass, field

from stride.runtime import BatchItem, Cache, PagedStorage
from stride.sampling import SamplingSettings
from stride.settings import ServingSettings
from stride.text import TextStream


class QueueFullError(RuntimeError):
    pass


@dataclass(eq=False)
class Sequence:
    history: list[int]
    max_new_tokens: int
    sampling: SamplingSettings
    text_stream: TextStream
    prompt_tokens: int = field(init=False)
    fed_tokens: int = 0
    cache: Cache | None = None
    paused: bool = False

    def __post_init__(self):
        self.prompt_tokens = len(self.history)

    @property
    def generated_tokens(self) -> int:
        return len(self.history) - self.prompt_tokens

    @property
    def most_cached_tokens(self) -> int:
        return self.prompt_tokens + self.max_new_tokens - 1


@dataclass(frozen=True)
class Chunk:
    sequence: Sequence
    tokens: int

    @property
    def reaches_the_end(self) -> bool:
        return self.sequence.fed_tokens + self.tokens == len(self.sequence.history)

    def batch_item(self) -> BatchItem:
        sequence = self.sequence
        start = sequence.fed_tokens
        return BatchItem(
            sequence.history[start : start + self.tokens],
            sequence.cache,
            int(self.reaches_the_end),
        )


class Scheduler:
    def __init__(self, storage: PagedStorage, settings: ServingSettings):
        self._storage = storage
        self._settings = settings
        self.waiting: deque[Sequence] = deque()
        self.active: list[Sequence] = []

    def submit(self, sequence: Sequence) -> None:
        settings = self._settings
        pages = -(-sequence.most_cached_tokens // settings.tokens_per_page)
        if pages > settings.capacity_pages:
            raise ValueError("the request needs more memory than the server has")
        most_open = settings.most_active + settings.most_waiting
        if len(self.active) + len(self.waiting) >= most_open:
            raise QueueFullError("too many requests are waiting")
        self.waiting.append(sequence)

    def remove(self, sequence: Sequence) -> None:
        if sequence in self.active:
            self.active.remove(sequence)
        elif sequence in self.waiting:
            self.waiting.remove(sequence)
        sequence.cache = None

    def admit(self) -> None:
        while self.waiting and len(self.active) < self._settings.most_active:
            cache = self._storage.open(self.waiting[0].most_cached_tokens)
            if cache is None:
                return
            sequence = self.waiting.popleft()
            sequence.cache = cache
            self.active.append(sequence)

    def plan(self) -> list[Chunk]:
        self.admit()
        ready = [sequence for sequence in self.active if not sequence.paused]
        decoding = [sequence for sequence in ready if sequence.generated_tokens]
        chunks = [Chunk(sequence, 1) for sequence in decoding]
        rows_left = self._settings.rows_per_step - len(chunks)
        for sequence in ready:
            if sequence.generated_tokens or rows_left == 0:
                continue
            unread = len(sequence.history) - sequence.fed_tokens
            tokens = min(unread, rows_left, self._settings.prompt_rows_per_request)
            chunks.append(Chunk(sequence, tokens))
            rows_left -= tokens
        return chunks
