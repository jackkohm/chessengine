from dataclasses import dataclass

from neuralchessengine.board.history import GameHistory


@dataclass(frozen=True)
class SelfPlayOutcome:
    """Structured record for one finished (or bounded-truncated) self-play game."""

    history: GameHistory
    result: str
    termination: str
    ply_count: int
