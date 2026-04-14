import chess

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.pretrain.next_move import build_next_move_pretrain_batch


def test_representation_pretrainer_emits_next_move_logits() -> None:
    game = GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("e2e4", "e7e5", "g1f3"),
    )
    batch = build_next_move_pretrain_batch([game], history_len=8)
    model = RepresentationPretrainer(ModelConfig())

    outputs = model(batch.board)

    assert outputs.next_move_logits.shape == (len(batch.next_move_targets), ModelConfig().move_vocab_size)
