import chess

import pytest

import neuralchessengine.pretrain.side_to_move as side_to_move_module
from neuralchessengine.board.history import GameHistory, HistoricalPosition
from neuralchessengine.pretrain.side_to_move import build_side_to_move_pretrain_batch


def _expected_consequence_targets(game: GameHistory) -> tuple[list[int], list[int], list[int]]:
    board = chess.Board(game.start_fen)
    next_in_check = []
    next_irreversible = []
    next_legal_count_bucket = []

    for uci in game.moves:
        move = chess.Move.from_uci(uci)
        next_irreversible.append(int(board.is_irreversible(move)))
        board.push(move)
        next_in_check.append(int(board.is_check()))
        next_legal_count_bucket.append(min(board.legal_moves.count(), 7))

    return next_in_check, next_irreversible, next_legal_count_bucket


def test_build_side_to_move_pretrain_batch_aligns_positions_with_consequence_targets() -> None:
    game = GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"),
    )

    batch = build_side_to_move_pretrain_batch([game], history_len=8)

    expected_in_check, expected_irreversible, expected_legal_count_bucket = _expected_consequence_targets(game)
    assert batch.next_in_check_targets.tolist() == expected_in_check
    assert batch.next_irreversible_targets.tolist() == expected_irreversible
    assert batch.next_legal_count_bucket_targets.tolist() == expected_legal_count_bucket
    assert batch.board.square_tokens.shape[0] == len(game.moves)
    assert not batch.board.history_mask[0].any()


def test_build_side_to_move_pretrain_batch_rejects_replay_target_count_mismatch(monkeypatch) -> None:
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

    monkeypatch.setattr(side_to_move_module, "replay_game_history", broken_replay)

    with pytest.raises(ValueError, match="align with consequence targets"):
        build_side_to_move_pretrain_batch([game], history_len=8)
