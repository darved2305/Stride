import hashlib
from collections import Counter
from dataclasses import dataclass

import numpy as np

VOCABULARY = 4096
PAGE_TOKENS = 16
FAMILY_SHARES = {"dialog": 0.4, "branch": 0.3, "document": 0.2, "unique": 0.1}
PREFIX_TOKENS = (256, 1024, 2048)
SUFFIX_TOKENS = (8, 32, 128, 256)
OUTPUT_TOKENS = (32, 128)
PAUSE_SECONDS = (0.2, 2.0, 20.0)
MOST_PROMPT_TOKENS = 3072
NOMINAL_FIRST_TOKEN_SECONDS = 0.2
NOMINAL_TOKEN_SECONDS = 0.012


@dataclass(frozen=True)
class Request:
    session: int
    family: str
    arrival_seconds: float
    prompt: tuple[int, ...]
    output_tokens: int

    @property
    def nominal_seconds(self) -> float:
        return NOMINAL_FIRST_TOKEN_SECONDS + self.output_tokens * NOMINAL_TOKEN_SECONDS


def next_token(token: int) -> int:
    return (1229 * token + 351) % VOCABULARY


def reply(prompt: tuple[int, ...], tokens: int) -> tuple[int, ...]:
    generated = []
    last = prompt[-1]
    for _ in range(tokens):
        last = next_token(last)
        generated.append(last)
    return tuple(generated)


class SessionWriter:
    def __init__(self, generator: np.random.Generator):
        self._generator = generator

    def tokens(self, count: int) -> tuple[int, ...]:
        return tuple(self._generator.integers(0, VOCABULARY, count).tolist())

    def pick(self, values: tuple) -> int | float:
        return values[int(self._generator.integers(len(values)))]

    def prompts(self, family: str) -> list[tuple[tuple[int, ...], int]]:
        shared = self.tokens(self.pick(PREFIX_TOKENS) + int(self._generator.integers(PAGE_TOKENS)))
        turns = 1 if family == "unique" else 2 + int(self._generator.integers(3))
        suffixes = self._generator.choice(VOCABULARY, turns, replace=False).tolist()
        written = []
        for first in suffixes:
            suffix = (first, *self.tokens(self.pick(SUFFIX_TOKENS) - 1))
            prompt = shared + suffix
            if len(prompt) > MOST_PROMPT_TOKENS:
                break
            output_tokens = self.pick(OUTPUT_TOKENS)
            written.append((prompt, output_tokens))
            if family == "dialog":
                shared = prompt + reply(prompt, output_tokens)
        return written


def make_trace(seed: int, requests: int, requests_per_second: float) -> list[Request]:
    generator = np.random.default_rng(seed)
    writer = SessionWriter(generator)
    written: Counter[str] = Counter()
    sessions = []
    while written.total() < requests:
        family = min(FAMILY_SHARES, key=lambda name: written[name] / FAMILY_SHARES[name])
        prompts = writer.prompts(family)
        pauses = [writer.pick(PAUSE_SECONDS) for _ in prompts]
        written[family] += len(prompts)
        sessions.append((family, prompts, pauses))
    generator.shuffle(sessions)
    starts = np.sort(generator.uniform(0, written.total() / requests_per_second, len(sessions)))
    trace = []
    for number, (start, (family, prompts, pauses)) in enumerate(zip(starts, sessions, strict=True)):
        arrival = float(start)
        for (prompt, output_tokens), pause in zip(prompts, pauses, strict=True):
            request = Request(number, family, arrival, prompt, output_tokens)
            trace.append(request)
            arrival += request.nominal_seconds + pause
    return sorted(trace, key=lambda request: request.arrival_seconds)


def digest(trace: list[Request]) -> str:
    content = hashlib.sha256()
    for request in trace:
        content.update(repr(request).encode())
    return content.hexdigest()
