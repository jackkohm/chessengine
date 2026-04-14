import chess

from neuralchessengine.board.history import GameHistory
from neuralchessengine.pretrain.repetition import build_repetition_pretrain_batch


def test_build_repetition_pretrain_batch_derives_repetition_classes_from_replay() -> None:
    game = GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"),
    )

    batch = build_repetition_pretrain_batch([game], history_len=8)

    assert batch.repetition_targets.tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 2]
