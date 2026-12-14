from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

WORD_MASK = 0xFFFFFFFF
PHILOX_ROUNDS = 10
PHILOX_MULTIPLIERS = (0xD2511F53, 0xCD9E8D57)
PHILOX_KEY_INCREMENTS = (0x9E3779B9, 0xBB67AE85)
SAMPLING_ORDER = (
    "unmapped_token_mask",
    "repetition_penalty",
    "temperature",
    "top_k",
    "min_p",
    "top_p",
    "inverse_cdf",
)


SAMPLE_ROWS_PER_TOKEN = 16
FIRST_PREFIX_TOKENS = 64
PREFIX_GROWTH = 8


class SamplingError(ValueError):
    pass


@dataclass(frozen=True)
class SamplingSettings:
    temperature: float = 0.0
    top_k: int = 0
    min_p: float = 0.0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    seed: int = 0

    def __post_init__(self):
        if not 0 <= self.temperature <= 2:
            raise SamplingError("temperature must be between 0 and 2")
        if self.top_k < 0:
            raise SamplingError("top_k must be 0 (disabled) or positive")
        if not 0 <= self.min_p <= 1:
            raise SamplingError("min_p must be between 0 and 1")
        if not 0 < self.top_p <= 1:
            raise SamplingError("top_p must be greater than 0 and at most 1")
        if not 0 < self.repetition_penalty <= 2:
            raise SamplingError("repetition_penalty must be greater than 0 and at most 2")
        if not 0 <= self.seed < 1 << 64:
            raise SamplingError("seed must be an unsigned 64-bit integer")


def philox4x32(
    counter: tuple[int, int, int, int], key: tuple[int, int]
) -> tuple[int, int, int, int]:
    c0, c1, c2, c3 = counter
    k0, k1 = key
    for _ in range(PHILOX_ROUNDS):
        product0 = PHILOX_MULTIPLIERS[0] * c0
        product1 = PHILOX_MULTIPLIERS[1] * c2
        c0, c1, c2, c3 = (
            (product1 >> 32) ^ c1 ^ k0,
            product1 & WORD_MASK,
            (product0 >> 32) ^ c3 ^ k1,
            product0 & WORD_MASK,
        )
        k0 = (k0 + PHILOX_KEY_INCREMENTS[0]) & WORD_MASK
        k1 = (k1 + PHILOX_KEY_INCREMENTS[1]) & WORD_MASK
    return c0, c1, c2, c3


def uniform(seed: int, token_index: int) -> float:
    words = philox4x32((token_index, 0, 0, 0), (seed & WORD_MASK, seed >> 32))
    return (words[0] + 0.5) / 2**32


def penalize_repetition(logits: np.ndarray, seen_ids: Iterable[int], penalty: float) -> np.ndarray:
    seen = np.fromiter(seen_ids, dtype=np.int64)
    penalized = logits.copy()
    values = logits[seen]
    penalized[seen] = np.where(values >= 0, values / penalty, values * penalty)
    return penalized


def adjusted_logits(
    logits: np.ndarray, seen_ids: Iterable[int], settings: SamplingSettings
) -> np.ndarray:
    if settings.repetition_penalty == 1:
        return logits
    return penalize_repetition(logits, seen_ids, settings.repetition_penalty)


def top_margin(logits: np.ndarray) -> float:
    best = int(np.argmax(logits))
    others = max(logits[:best].max(initial=-np.inf), logits[best + 1 :].max(initial=-np.inf))
    return float(logits[best] - others)


def ranked_ids(logits: np.ndarray, count: int) -> np.ndarray:
    if count >= logits.size:
        return np.argsort(-logits, kind="stable")
    sample = logits[:: max(1, logits.size // (count * SAMPLE_ROWS_PER_TOKEN))]
    edge = np.partition(sample, sample.size - count)[sample.size - count]
    pool = np.flatnonzero(logits >= edge)
    if pool.size > count * SAMPLE_ROWS_PER_TOKEN:
        values = logits[pool]
        pool = pool[values >= np.partition(values, values.size - count)[values.size - count]]
    return pool[np.argsort(-logits[pool], kind="stable")[:count]]


def truncated_distribution(
    logits: np.ndarray,
    ids: np.ndarray,
    settings: SamplingSettings,
    total: float | None,
    kept_tokens: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    scaled = logits[ids].astype(np.float64) / settings.temperature
    probabilities = np.exp(scaled - scaled[0])
    if total is None:
        kept_tokens = np.count_nonzero(probabilities >= settings.min_p)
        ids, probabilities = ids[:kept_tokens], probabilities[:kept_tokens]
        total = probabilities.sum()
    probabilities = probabilities / total
    if settings.top_p == 1:
        cumulative = np.cumsum(probabilities)
        return ids, cumulative / cumulative[-1] if ids.size == kept_tokens else cumulative
    kept = int(np.searchsorted(np.cumsum(probabilities), settings.top_p)) + 1
    ids, probabilities = ids[:kept], probabilities[:kept]
    cumulative = np.cumsum(probabilities / probabilities.sum())
    return ids, cumulative / cumulative[-1]


def cumulative_distribution(
    logits: np.ndarray, settings: SamplingSettings, draw: float
) -> tuple[np.ndarray, np.ndarray]:
    if settings.top_k:
        return truncated_distribution(
            logits, ranked_ids(logits, settings.top_k), settings, None, None
        )
    scaled = logits.astype(np.float64) / settings.temperature
    weights = np.exp(scaled - scaled.max())
    kept = weights >= settings.min_p
    kept_tokens, total = int(np.count_nonzero(kept)), weights[kept].sum()
    target = settings.top_p if settings.top_p < 1 else draw
    count = FIRST_PREFIX_TOKENS
    while True:
        ids = ranked_ids(logits, min(count, kept_tokens))
        if ids.size == kept_tokens:
            return truncated_distribution(logits, ids, settings, None, None)
        if np.cumsum(weights[ids])[-2] / total > target:
            return truncated_distribution(logits, ids, settings, total, kept_tokens)
        count *= PREFIX_GROWTH


def choose_token(
    logits: np.ndarray, seen_ids: Iterable[int], settings: SamplingSettings, token_index: int
) -> int:
    best = int(np.argmax(logits))
    if np.isneginf(logits[best]):
        raise SamplingError("no token is allowed")
    if not np.isfinite(logits[best]):
        raise SamplingError("logits contain NaN or positive infinity")
    adjusted = adjusted_logits(logits, seen_ids, settings)
    if settings.temperature == 0:
        return best if adjusted is logits else int(np.argmax(adjusted))
    draw = uniform(settings.seed, token_index)
    ids, cumulative = cumulative_distribution(adjusted, settings, draw)
    return int(ids[np.searchsorted(cumulative, draw, side="right")])


def choice_is_clear(
    logits: np.ndarray,
    seen_ids: Iterable[int],
    settings: SamplingSettings,
    token_index: int,
    margin: float,
) -> bool:
    logits = adjusted_logits(logits, seen_ids, settings)
    if settings.temperature == 0:
        return top_margin(logits) > margin
    draw = uniform(settings.seed, token_index)
    ids, cumulative = cumulative_distribution(logits, settings, draw)
    choice = int(np.searchsorted(cumulative, draw, side="right"))
    largest_mass_shift = margin / (4 * settings.temperature)
    if choice > 0 and (
        draw - cumulative[choice - 1] <= largest_mass_shift
        or logits[ids[choice - 1]] - logits[ids[choice]] <= margin
    ):
        return False
    if choice == len(ids) - 1:
        return len(ids) == 1
    return bool(
        cumulative[choice] - draw > largest_mass_shift
        and logits[ids[choice]] - logits[ids[choice + 1]] > margin
    )
