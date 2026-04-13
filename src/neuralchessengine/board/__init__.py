"""Board representation: square-token encoding, move vocabulary, legal-move masks."""

from neuralchessengine.board.encoding import encode_fens
from neuralchessengine.board.move_vocab import MOVE_VOCAB, legal_move_mask, move_to_index
from neuralchessengine.board.state import BoardBatch

__all__ = [
    "BoardBatch",
    "MOVE_VOCAB",
    "encode_fens",
    "legal_move_mask",
    "move_to_index",
]
