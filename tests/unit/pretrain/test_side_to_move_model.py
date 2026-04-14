import chess

import torch
from torch import nn

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.pretrain.side_to_move import build_side_to_move_pretrain_batch


def test_representation_pretrainer_emits_side_to_move_logits() -> None:
    game = GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"),
    )
    batch = build_side_to_move_pretrain_batch([game], history_len=8)
    model = RepresentationPretrainer(ModelConfig())

    outputs = model(batch.board)

    assert outputs.next_in_check_logits.shape == (len(batch.next_in_check_targets), 2)
    assert outputs.next_irreversible_logits.shape == (len(batch.next_irreversible_targets), 2)
    assert outputs.next_legal_count_bucket_logits.shape == (len(batch.next_legal_count_bucket_targets), 8)


def test_representation_pretrainer_routes_side_to_move_heads_through_pooled_token() -> None:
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
        model.next_in_check_head.weight[0, 0] = 1.0
        model.next_irreversible_head.weight[0, 0] = 1.0
        model.next_legal_count_bucket_head.weight[0, 0] = 1.0

    outputs = model(DummyBoard(config.seq_len))

    assert outputs.next_in_check_logits[0, 0].item() == 1.0
    assert outputs.next_irreversible_logits[0, 0].item() == 1.0
    assert outputs.next_legal_count_bucket_logits[0, 0].item() == 1.0
