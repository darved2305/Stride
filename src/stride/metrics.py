from bisect import bisect_left
from collections import Counter

FIRST_TOKEN_SECONDS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)


class Histogram:
    def __init__(self, bounds: tuple[float, ...]):
        self._bounds = bounds
        self._counts = [0] * (len(bounds) + 1)
        self._sum = 0.0

    def add(self, value: float) -> None:
        self._counts[bisect_left(self._bounds, value)] += 1
        self._sum += value

    def lines(self, name: str) -> list[str]:
        lines = [f"# TYPE {name} histogram"]
        total = 0
        for bound, count in zip((*self._bounds, "+Inf"), self._counts, strict=True):
            total += count
            lines.append(f'{name}_bucket{{le="{bound}"}} {total}')
        return [*lines, f"{name}_sum {self._sum}", f"{name}_count {total}"]


class EngineMetrics:
    def __init__(self):
        self.finished: Counter[str] = Counter()
        self.tokens: Counter[str] = Counter()
        self.steps = 0
        self.first_token = Histogram(FIRST_TOKEN_SECONDS)


def counter_lines(name: str, label: str, counts: Counter[str]) -> list[str]:
    return [
        f"# TYPE {name} counter",
        *(f'{name}{{{label}="{key}"}} {counts[key]}' for key in sorted(counts)),
    ]


def render_metrics(
    metrics: EngineMetrics, refused: Counter[str], active: int, waiting: int, pages
) -> str:
    page_states = ("free", "held", "idle", "draining", "unscrubbed")
    lines = [
        *counter_lines("stride_requests_finished_total", "reason", metrics.finished),
        *counter_lines("stride_requests_refused_total", "code", refused),
        *counter_lines("stride_tokens_total", "kind", metrics.tokens),
        "# TYPE stride_steps_total counter",
        f"stride_steps_total {metrics.steps}",
        "# TYPE stride_requests_open gauge",
        f'stride_requests_open{{state="active"}} {active}',
        f'stride_requests_open{{state="waiting"}} {waiting}',
        "# TYPE stride_pages gauge",
        *(
            f'stride_pages{{state="{name}"}} {getattr(pages, f"{name}_pages")}'
            for name in page_states
        ),
        *metrics.first_token.lines("stride_first_token_seconds"),
    ]
    return "\n".join(lines) + "\n"
