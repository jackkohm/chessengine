import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.model.heads import OutputHeads
from neuralchessengine.model.recurrent import RecurrentPlanner


def test_recurrent_planner_emits_extended_value_logits() -> None:
    board = build_synthetic_trace_batch(batch_size=2).board
    model = RecurrentPlanner(ModelConfig(num_recurrent_steps=3))

    outputs = model(board)

    assert outputs.mate_distance_logits.shape == (2, 6)
    assert outputs.conversion_logits.shape == (2, 4)


def test_output_heads_route_conversion_logits_independently_from_collapse_logits() -> None:
    config = ModelConfig(d_model=4)
    heads = OutputHeads(config)
    with torch.no_grad():
        for parameter in heads.parameters():
            parameter.zero_()
        heads.conversion_head.bias.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32))
        heads.collapse_head.bias.copy_(torch.tensor([-1.0, -2.0, -3.0, -4.0], dtype=torch.float32))

    pooled = torch.zeros(2, config.d_model, dtype=torch.float32)
    legal_move_mask = torch.ones(2, config.move_vocab_size, dtype=torch.bool)
    outputs = heads(pooled, legal_move_mask)

    expected_conversion = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]],
        dtype=torch.float32,
    )
    expected_collapse = torch.tensor(
        [[-1.0, -2.0, -3.0, -4.0], [-1.0, -2.0, -3.0, -4.0]],
        dtype=torch.float32,
    )
    assert torch.equal(outputs.conversion_logits, expected_conversion)
    assert torch.equal(outputs.collapse_logits, expected_collapse)
