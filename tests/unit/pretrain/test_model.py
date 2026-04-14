import torch
from torch import nn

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


def test_representation_pretrainer_routes_pooled_and_square_tokens_to_different_heads() -> None:
    class ConstantModule(nn.Module):
        def __init__(self, output):
            super().__init__()
            self.output = output

        def forward(self, *args, **kwargs):
            return self.output

    class DummyBoard:
        def __init__(self, seq_len: int) -> None:
            self._padding_mask = torch.zeros(1, seq_len, dtype=torch.bool)

        def padding_mask(self) -> torch.Tensor:
            return self._padding_mask

    config = ModelConfig(d_model=1, num_heads=1, ffn_dim=4)
    model = RepresentationPretrainer(config)
    dummy_tokens = torch.zeros(1, config.seq_len, 1, dtype=torch.float32)
    encoded = torch.full((1, config.seq_len, 1), 2.0, dtype=torch.float32)
    encoded[:, 0, 0] = 1.0
    model.embedder = ConstantModule(dummy_tokens)
    model.trunk = ConstantModule(encoded)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.masked_square_head.weight[0, 0] = 1.0
        model.legal_move_head.weight[0, 0] = 1.0
        model.attack_map_head.weight[0, 0] = 1.0
        model.drawability_head.weight[0, 0] = 1.0
        model.next_move_head.weight[0, 0] = 1.0

    outputs = model(DummyBoard(config.seq_len))

    assert outputs.legal_move_logits[0, 0].item() == 1.0
    assert outputs.drawability_logits[0, 0].item() == 1.0
    assert outputs.next_move_logits[0, 0].item() == 1.0
    assert outputs.masked_square_logits[0, 0, 0].item() == 2.0
    assert outputs.attack_map_logits[0, 0, 0].item() == 2.0
