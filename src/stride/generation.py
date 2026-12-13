from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from stride.config import ModelSpec
from stride.runtime import Backend
from stride.sampling import SamplingSettings, choice_is_clear, choose_token
from stride.settings import SpeculationSettings
from stride.speculation import LookupDrafter
from stride.text import TextStream


class RequestError(ValueError):
    pass


@dataclass(frozen=True)
class TokenEvent:
    token: int
    text: str
    finish_reason: Literal["stop", "length"] | None


def validate_request(
    spec: ModelSpec, prompt_ids: Sequence[int], max_new_tokens: int, max_sequence_tokens: int
) -> None:
    if not prompt_ids:
        raise RequestError("prompt is empty")
    if max_new_tokens < 1:
        raise RequestError("at least one output token is required")
    limit = min(max_sequence_tokens, spec.max_positions)
    if len(prompt_ids) + max_new_tokens > limit:
        raise RequestError(
            f"{len(prompt_ids)} prompt tokens plus {max_new_tokens} output tokens "
            f"exceed the {limit}-token limit"
        )
    if min(prompt_ids) < 0 or max(prompt_ids) >= spec.vocabulary_rows:
        raise RequestError("prompt contains an ID outside the vocabulary")


def masked(logits: np.ndarray, mapped_tokens: int) -> np.ndarray:
    logits[..., mapped_tokens:] = -np.inf
    return logits


def plain_tokens(
    backend: Backend,
    history: list[int],
    capacity_tokens: int,
    sampling: SamplingSettings,
    mapped_tokens: int,
    use_cache: bool,
) -> Iterator[int]:
    prompt_tokens = len(history)
    cache = backend.create_cache(capacity_tokens)
    pending = history
    while True:
        if not use_cache:
            cache = backend.create_cache(capacity_tokens)
        logits = masked(backend.forward(pending, cache), mapped_tokens)
        token = choose_token(logits, history, sampling, len(history) - prompt_tokens)
        history.append(token)
        yield token
        pending = [token] if use_cache else history


def speculative_tokens(
    backend: Backend,
    history: list[int],
    capacity_tokens: int,
    sampling: SamplingSettings,
    mapped_tokens: int,
    settings: SpeculationSettings,
) -> Iterator[int]:
    prompt_tokens = len(history)
    cache = backend.create_cache(capacity_tokens)
    drafter = LookupDrafter(settings, history)
    pending = history[:]
    while True:
        most_tokens = capacity_tokens - len(history)
        if backend.identical_rows > 1:
            most_tokens = min(most_tokens, backend.identical_rows - 1)
        draft = drafter.propose(most_tokens) if cache.committed_tokens else []
        rows = len(draft) + 1
        first_row = cache.committed_tokens + len(pending)
        logits = masked(backend.score([*pending, *draft], cache, rows), mapped_tokens)
        accepted = 0
        while True:
            row = logits[accepted]
            token_index = len(history) - prompt_tokens
            if rows > backend.identical_rows and not choice_is_clear(
                row, history, sampling, token_index, settings.recheck_margin
            ):
                cache.truncate(first_row + accepted - 1)
                row = masked(backend.forward(history[-1:], cache), mapped_tokens)
                rows = accepted + 1
            token = choose_token(row, history, sampling, token_index)
            history.append(token)
            drafter.extend([token])
            yield token
            if accepted + 1 >= rows or token != draft[accepted]:
                break
            accepted += 1
        drafter.record(len(draft), accepted)
        cache.truncate(first_row + accepted)
        pending = history[-1:]


def generate(
    spec: ModelSpec,
    backend: Backend,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    sampling: SamplingSettings,
    text_stream: TextStream,
    max_sequence_tokens: int,
    use_cache: bool = True,
    speculation: SpeculationSettings | None = None,
) -> Iterator[TokenEvent]:
    validate_request(spec, prompt_ids, max_new_tokens, max_sequence_tokens)
    if speculation is not None and not use_cache:
        raise RequestError("speculation needs the cache")
    history = list(prompt_ids)
    capacity_tokens = len(prompt_ids) + max_new_tokens - 1
    mapped_tokens = text_stream.mapped_tokens
    if speculation is None:
        tokens = plain_tokens(backend, history, capacity_tokens, sampling, mapped_tokens, use_cache)
    else:
        tokens = speculative_tokens(
            backend, history, capacity_tokens, sampling, mapped_tokens, speculation
        )
    for count, token in enumerate(tokens, start=1):
        text = text_stream.push(token)
        if token in spec.stop_ids or text_stream.stopped:
            yield TokenEvent(token, text + text_stream.finish(), "stop")
            return
        if count == max_new_tokens:
            yield TokenEvent(token, text + text_stream.finish(), "length")
            return
        yield TokenEvent(token, text, None)
