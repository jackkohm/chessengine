import chess

from neuralchessengine.board.encoding import encode_fens
from neuralchessengine.board.move_vocab import move_to_index


def test_encode_fens_returns_square_tokens_globals_and_legal_mask() -> None:
    batch = encode_fens([chess.STARTING_FEN, "4k3/8/8/8/8/8/4K3/8 w - - 0 1"])

    assert batch.square_tokens.shape == (2, 64)
    assert batch.global_features.shape == (2, 8)
    assert batch.legal_move_mask.shape[0] == 2
    assert bool(batch.legal_move_mask[0, move_to_index("e2e4")])
