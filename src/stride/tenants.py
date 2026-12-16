import math
from dataclasses import dataclass

SECONDS_PER_MINUTE = 60


@dataclass(frozen=True)
class Tenant:
    name: str = ""
    weight: float = 1.0
    most_open: int | None = None
    tokens_per_minute: int | None = None

    def __post_init__(self):
        if type(self.weight) not in (int, float) or not 0 < self.weight < math.inf:
            raise ValueError("weight must be a positive number")
        for name in ("most_open", "tokens_per_minute"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer")


ANONYMOUS = Tenant()


class RateLimitError(RuntimeError):
    def __init__(self, retry_seconds: int):
        super().__init__("the token allowance is used up for now")
        self.retry_seconds = retry_seconds


class TokenBudget:
    def __init__(self, tokens_per_minute: int, now: float):
        self._most = tokens_per_minute
        self._available = float(tokens_per_minute)
        self._updated = now

    def available(self, now: float) -> float:
        earned = (now - self._updated) * self._most / SECONDS_PER_MINUTE
        self._available = min(self._available + earned, float(self._most))
        self._updated = now
        return self._available

    def change_rate(self, tokens_per_minute: int, now: float) -> None:
        self.available(now)
        self._most = tokens_per_minute

    def take(self, tokens: int, now: float) -> None:
        if tokens > self._most:
            raise ValueError("the request needs more tokens than the allowance per minute")
        missing = tokens - self.available(now)
        if missing > 0:
            raise RateLimitError(math.ceil(missing * SECONDS_PER_MINUTE / self._most))
        self._available -= tokens

    def give_back(self, tokens: int, now: float) -> None:
        self._available = self.available(now) + tokens
