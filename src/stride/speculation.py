from collections.abc import Sequence

from stride.settings import SpeculationSettings


class LookupDrafter:
    def __init__(self, settings: SpeculationSettings, history: Sequence[int]):
        self._settings = settings
        self._history: list[int] = []
        self._latest_end: dict[tuple[int, ...], int] = {}
        self._previous_end: dict[tuple[int, ...], int] = {}
        self._draft_tokens = settings.initial_draft_tokens
        self.extend(history)

    def extend(self, tokens: Sequence[int]) -> None:
        for token in tokens:
            self._history.append(token)
            end = len(self._history)
            for length in range(
                self._settings.shortest_match, min(self._settings.longest_match, end) + 1
            ):
                key = tuple(self._history[end - length :])
                if key in self._latest_end:
                    self._previous_end[key] = self._latest_end[key]
                self._latest_end[key] = end

    def propose(self, most_tokens: int) -> list[int]:
        count = min(self._draft_tokens, most_tokens)
        if count <= 0:
            return []
        end = len(self._history)
        longest = min(self._settings.longest_match, end)
        for length in range(longest, self._settings.shortest_match - 1, -1):
            match_end = self._previous_end.get(tuple(self._history[end - length :]))
            if match_end is not None:
                period = end - match_end
                return [self._history[match_end + index % period] for index in range(count)]
        return []

    def record(self, proposed: int, accepted: int) -> None:
        if proposed == 0:
            return
        if accepted == proposed:
            grown = self._draft_tokens * 2
            self._draft_tokens = min(grown, self._settings.most_draft_tokens)
        else:
            self._draft_tokens = max(accepted, self._settings.fewest_draft_tokens)
