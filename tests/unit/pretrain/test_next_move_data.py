import chess

from neuralchessengine.board.history import GameHistory
from neuralchessengine.board.move_vocab import move_to_index
from neuralchessengine.pretrain.next_move import build_next_move_pretrain_batch


def test_build_next_move_pretrain_batch_aligns_positions_with_next_moves() -> None:
    game = GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("e2e4", "e7e5", "g1f3"),
    )

    batch = build_next_move_pretrain_batch([game], history_len=8)

    assert batch.next_move_targets.tolist() == [
        move_to_index("e2e4"),
        move_to_index("e7e5"),
        move_to_index("g1f3"),
    ]
    assert batch.board.square_tokens.shape[0] == 3
    assert not batch.board.history_mask[0].any()
