import chess

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.pretrain.repetition import build_repetition_pretrain_batch


def test_representation_pretrainer_emits_repetition_logits() -> None:
    game = GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("g1f3", "g8f6", "f3g1", "f6g8"),
    )
    batch = build_repetition_pretrain_batch([game], history_len=8)
    model = RepresentationPretrainer(ModelConfig())

    outputs = model(batch.board)

    assert outputs.repetition_logits.shape == (len(batch.repetition_targets), 3)
