import chess

import pytest

import neuralchessengine.pretrain.next_move as next_move_module
from neuralchessengine.board.history import HistoricalPosition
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


def test_build_next_move_pretrain_batch_rejects_replay_target_count_mismatch(monkeypatch) -> None:
    game = GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("e2e4",),
    )

    def broken_replay(_game: GameHistory, history_len: int) -> list[HistoricalPosition]:
        return [
            HistoricalPosition(chess.STARTING_FEN, (), ()),
            HistoricalPosition(chess.STARTING_FEN, (), ()),
            HistoricalPosition(chess.STARTING_FEN, (), ()),
        ]

    monkeypatch.setattr(next_move_module, "replay_game_history", broken_replay)

    with pytest.raises(ValueError, match="align with next-move targets"):
        build_next_move_pretrain_batch([game], history_len=8)
