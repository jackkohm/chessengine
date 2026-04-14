from collections import deque

from neuralchessengine.selfplay.types import SelfPlayOutcome


class RecentGamesBuffer:
    """FIFO store of the most recent self-play outcomes (for later mixing / replay)."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._capacity = capacity
        self._games: deque[SelfPlayOutcome] = deque(maxlen=capacity)

    def push(self, outcome: SelfPlayOutcome) -> None:
        self._games.append(outcome)

    def __len__(self) -> int:
        return len(self._games)

    def __iter__(self):
        return iter(self._games)

    def as_tuple(self) -> tuple[SelfPlayOutcome, ...]:
        return tuple(self._games)
