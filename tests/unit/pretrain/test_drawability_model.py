import chess

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.drawability import build_drawability_pretrain_batch
from neuralchessengine.pretrain.model import RepresentationPretrainer


def test_representation_pretrainer_emits_drawability_logits() -> None:
    game = GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("g1f3", "g8f6", "f3g1", "f6g8") * 2,
    )
    batch = build_drawability_pretrain_batch([game], history_len=8)
    model = RepresentationPretrainer(ModelConfig())

    outputs = model(batch.board)

    assert outputs.drawability_logits.shape == (len(batch.drawability_targets), 3)
