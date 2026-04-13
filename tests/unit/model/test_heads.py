import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.model.heads import BaselinePlanner


def test_baseline_model_emits_policy_and_distributional_values() -> None:
    batch = build_synthetic_trace_batch(batch_size=2).board
    model = BaselinePlanner(ModelConfig())
    outputs = model(batch)

    assert outputs.policy_logits.shape == (2, batch.legal_move_mask.shape[1])
    assert outputs.wdl_logits.shape == (2, 3)
    assert outputs.move_quality_logits.shape == (2, 8)
    assert outputs.collapse_logits.shape == (2, 4)
