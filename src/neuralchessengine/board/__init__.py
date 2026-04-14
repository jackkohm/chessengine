"""Board representation: square-token encoding, move vocabulary, legal-move masks."""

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
