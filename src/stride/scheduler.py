from collections import Counter, deque
from dataclasses import dataclass, field

from stride.runtime import BatchItem, PagedCache, PagedStorage
from stride.sampling import SamplingSettings
from stride.settings import ServingSettings
from stride.tenants import ANONYMOUS, Tenant
from stride.text import TextStream


class QueueFullError(RuntimeError):
    pass


class TenantQueueFullError(QueueFullError):
    pass


@dataclass(eq=False)
class Sequence:
    history: list[int]
    max_new_tokens: int
    sampling: SamplingSettings
    text_stream: TextStream
    tenant: Tenant = ANONYMOUS
    prompt_tokens: int = field(init=False)
    fed_tokens: int = 0
    reused_tokens: int = 0
    cache: PagedCache | None = None
    paused: bool = False
    times_passed: int = 0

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


def common_pages(first: list[int], second: list[int], most_tokens: int, page_tokens: int) -> int:
    pages = 0
    for start in range(0, most_tokens - page_tokens + 1, page_tokens):
        end = start + page_tokens
        if first[start:end] != second[start:end]:
            break
        pages += 1
    return pages


class Scheduler:
    def __init__(self, storage: PagedStorage, settings: ServingSettings):
        self._storage = storage
        self._settings = settings
        self.waiting: deque[Sequence] = deque()
        self.active: list[Sequence] = []
        self.served: dict[str, float] = {}

    def submit(self, sequence: Sequence) -> None:
        settings = self._settings
        pages = -(-sequence.most_cached_tokens // settings.tokens_per_page)
        if pages > settings.capacity_pages:
            raise ValueError("the request needs more memory than the server has")
        most_open = settings.most_active + settings.most_waiting
        if len(self.active) + len(self.waiting) >= most_open:
            raise QueueFullError("too many requests are waiting")
        tenant = sequence.tenant
        open_names = [other.tenant.name for other in (*self.active, *self.waiting)]
        most_open = tenant.most_open or (settings.most_open_per_tenant if tenant.name else None)
        if most_open is not None and open_names.count(tenant.name) >= most_open:
            raise TenantQueueFullError("this key has too many open requests")
        if not open_names:
            self.served.clear()
        if tenant.name not in open_names:
            least = min((self.served[name] for name in open_names), default=0.0)
            self.served[tenant.name] = max(self.served.get(tenant.name, 0.0), least)
        self.waiting.append(sequence)

    def charge(self, chunk: Chunk) -> None:
        sequence = chunk.sequence
        row_cost = self._settings.decode_row_cost if sequence.generated_tokens else 1.0
        self.served[sequence.tenant.name] += chunk.tokens * row_cost / sequence.tenant.weight

    def remove(self, sequence: Sequence) -> None:
        if sequence in self.active:
            self.active.remove(sequence)
        elif sequence in self.waiting:
            self.waiting.remove(sequence)
        sequence.cache = None

    def open_cache(self, sequence: Sequence) -> PagedCache | None:
        if not self._settings.prefix_sharing:
            return self._storage.open(sequence.most_cached_tokens)
        return self._storage.open_shared(
            sequence.most_cached_tokens, sequence.history, sequence.tenant.name
        )

    def waits_for_shared_prompt(self, sequence: Sequence) -> bool:
        if not self._settings.prefix_sharing:
            return False
        page_tokens = self._settings.tokens_per_page
        for other in self.active:
            if other.tenant.name != sequence.tenant.name or other.fed_tokens >= other.prompt_tokens:
                continue
            most_tokens = min(other.prompt_tokens, sequence.prompt_tokens - 1)
            shared = common_pages(other.history, sequence.history, most_tokens, page_tokens)
            if other.fed_tokens < shared * page_tokens:
                return True
        return False

    def next_in_line(self) -> list[Sequence]:
        active = Counter(sequence.tenant.name for sequence in self.active if sequence.tenant.name)
        first = {}
        for sequence in self.waiting:
            name = sequence.tenant.name
            if (
                name not in first
                and active[name] < self._settings.most_active_per_tenant
                and not self.waits_for_shared_prompt(sequence)
            ):
                first[name] = sequence
        return sorted(
            first.values(),
            key=lambda sequence: (
                sequence.times_passed < self._settings.most_passes,
                self.served[sequence.tenant.name],
            ),
        )

    def admit_one(self) -> bool:
        blocked = []
        for sequence in self.next_in_line():
            cache = self.open_cache(sequence)
            if cache is not None:
                for passed in blocked:
                    passed.times_passed += 1
                self.waiting.remove(sequence)
                sequence.cache = cache
                sequence.fed_tokens = sequence.reused_tokens = cache.committed_tokens
                self.active.append(sequence)
                return True
            if sequence.times_passed >= self._settings.most_passes:
                return False
            blocked.append(sequence)
        return False

    def admit(self) -> None:
        while self.waiting and len(self.active) < self._settings.most_active:
            if not self.admit_one():
                return

    def plan(self) -> list[Chunk]:
        self.admit()
        ready = [sequence for sequence in self.active if not sequence.paused]
        decoding = [sequence for sequence in ready if sequence.generated_tokens]
        chunks = [Chunk(sequence, 1) for sequence in decoding]
        rows_left = self._settings.rows_per_step - len(chunks)
        for sequence in sorted(ready, key=lambda sequence: self.served[sequence.tenant.name]):
            if sequence.generated_tokens or rows_left == 0:
                continue
            unread = len(sequence.history) - sequence.fed_tokens
            tokens = min(unread, rows_left, self._settings.prompt_rows_per_request)
            chunks.append(Chunk(sequence, tokens))
            rows_left -= tokens
        return chunks
