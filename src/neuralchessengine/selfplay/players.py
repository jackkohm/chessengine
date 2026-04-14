import chess


class ScriptedMoveSelector:
    """Deterministic test double: plays a fixed UCI sequence from the opening."""

    def __init__(self, moves: list[str] | tuple[str, ...]) -> None:
        self._planned = list(moves)

    def select_move(self, board: chess.Board) -> str:
        if not self._planned:
            raise RuntimeError("ScriptedMoveSelector exhausted before the game ended")
        return self._planned.pop(0)
