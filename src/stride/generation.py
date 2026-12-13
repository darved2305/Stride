from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from stride.config import ModelSpec
from stride.loading import ModelWeights
from stride.reference.kv import KeyValueCache
from stride.reference.model import forward
from stride.sampling import SamplingSettings, choose_token
from stride.text import TextStream

MAX_SEQUENCE_TOKENS = 2048


class RequestError(ValueError):
    pass


@dataclass(frozen=True)
class TokenEvent:
    token: int
    text: str
    finish_reason: Literal["stop", "length"] | None


def validate_request(spec: ModelSpec, prompt_ids: Sequence[int], max_new_tokens: int) -> None:
    if not prompt_ids:
        raise RequestError("prompt is empty")
    if max_new_tokens < 1:
        raise RequestError("at least one output token is required")
    limit = min(MAX_SEQUENCE_TOKENS, spec.max_positions)
    if len(prompt_ids) + max_new_tokens > limit:
        raise RequestError(
            f"{len(prompt_ids)} prompt tokens plus {max_new_tokens} output tokens "
            f"exceed the {limit}-token limit"
        )
    if min(prompt_ids) < 0 or max(prompt_ids) >= spec.vocabulary_rows:
        raise RequestError("prompt contains an ID outside the vocabulary")


def generate(
    spec: ModelSpec,
    weights: ModelWeights,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    sampling: SamplingSettings,
    text_stream: TextStream,
    use_cache: bool = True,
) -> Iterator[TokenEvent]:
    validate_request(spec, prompt_ids, max_new_tokens)
    history = list(prompt_ids)
    cache = KeyValueCache(spec, len(prompt_ids) + max_new_tokens - 1) if use_cache else None
    pending_ids = history
    for token_index in range(max_new_tokens):
        logits = forward(spec, weights, pending_ids, cache)
        logits[text_stream.mapped_tokens :] = -np.inf
        token = choose_token(logits, history, sampling, token_index)
        history.append(token)
        text = text_stream.push(token)
        if token in spec.stop_ids or text_stream.stopped:
            yield TokenEvent(token, text + text_stream.finish(), "stop")
            return
        if token_index == max_new_tokens - 1:
            yield TokenEvent(token, text + text_stream.finish(), "length")
            return
        yield TokenEvent(token, text, None)
        pending_ids = [token] if use_cache else history
