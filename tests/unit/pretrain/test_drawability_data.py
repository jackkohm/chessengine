import chess

from neuralchessengine.board.history import GameHistory
from neuralchessengine.pretrain.drawability import build_drawability_pretrain_batch


def test_build_drawability_pretrain_batch_includes_initial_and_replayed_positions() -> None:
    game = GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("g1f3", "g8f6", "f3g1", "f6g8") * 4,
    )

    batch = build_drawability_pretrain_batch([game], history_len=8)

    assert batch.drawability_targets.tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2]
    assert batch.board.square_tokens.shape[0] == len(game.moves) + 1
    assert not batch.board.history_mask[0].any()
    assert batch.board.history_mask[-1].sum().item() == 8


def test_build_drawability_pretrain_batch_classifies_zero_move_replays_with_precedence() -> None:
    batch = build_drawability_pretrain_batch(
        [
            GameHistory(start_fen=chess.STARTING_FEN, moves=()),
            GameHistory(start_fen="4k2r/8/8/8/8/8/8/R3K3 w Qk - 100 1", moves=()),
            GameHistory(start_fen="4k2r/8/8/8/8/8/8/R3K3 w Qk - 150 1", moves=()),
        ],
        history_len=8,
    )

    assert batch.drawability_targets.tolist() == [0, 1, 2]
    assert batch.board.square_tokens.shape[0] == 3
    assert not batch.board.history_mask.any()
