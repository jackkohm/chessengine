"""Board representation: square-token encoding, move vocabulary, legal-move masks."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from neuralchessengine.board.encoding import encode_fens, encode_history_positions
    from neuralchessengine.board.history import GameHistory, HistoricalPosition, replay_game_history
    from neuralchessengine.board.move_vocab import MOVE_VOCAB, legal_move_mask, move_to_index
    from neuralchessengine.board.state import BoardBatch

__all__ = [
    "BoardBatch",
    "GameHistory",
    "HistoricalPosition",
    "MOVE_VOCAB",
    "encode_fens",
    "encode_history_positions",
    "legal_move_mask",
    "move_to_index",
    "replay_game_history",
]

_EXPORT_MODULES = {
    "BoardBatch": "neuralchessengine.board.state",
    "GameHistory": "neuralchessengine.board.history",
    "HistoricalPosition": "neuralchessengine.board.history",
    "MOVE_VOCAB": "neuralchessengine.board.move_vocab",
    "encode_fens": "neuralchessengine.board.encoding",
    "encode_history_positions": "neuralchessengine.board.encoding",
    "legal_move_mask": "neuralchessengine.board.move_vocab",
    "move_to_index": "neuralchessengine.board.move_vocab",
    "replay_game_history": "neuralchessengine.board.history",
}


def __getattr__(name: str) -> Any:
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(_EXPORT_MODULES[name])
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
