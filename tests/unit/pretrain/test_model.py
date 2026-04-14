from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.data import build_pretrain_batch
from neuralchessengine.pretrain.model import RepresentationPretrainer


def test_representation_pretrainer_emits_pretraining_logits() -> None:
    fens = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
    ]
    batch = build_pretrain_batch(fens, mask_probability=0.5, seed=7)
    model = RepresentationPretrainer(ModelConfig())

    outputs = model(batch.board)

    assert outputs.masked_square_logits.shape == (2, 64, 13)
    assert outputs.legal_move_logits.shape == (2, batch.legal_move_targets.shape[1])
    assert outputs.attack_map_logits.shape == (2, 64, 2)
