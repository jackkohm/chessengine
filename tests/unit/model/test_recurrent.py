import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.data.trace_motifs import TACTICAL_MOTIF_DIM
from neuralchessengine.model.recurrent import PlannerStep, RecurrentPlanner


def test_recurrent_planner_returns_per_step_policy_and_halting_traces() -> None:
    batch = build_synthetic_trace_batch(batch_size=2).board
    model = RecurrentPlanner(ModelConfig(num_recurrent_steps=3))
    outputs = model(batch)

    assert outputs.policy_logits.shape == (2, batch.legal_move_mask.shape[1])
    assert outputs.motif_logits.shape == (2, TACTICAL_MOTIF_DIM)
    assert outputs.step_motif_logits.shape == (3, 2, TACTICAL_MOTIF_DIM)
    assert outputs.step_policy_logits.shape == (3, 2, batch.legal_move_mask.shape[1])
    assert outputs.uncertainty.shape == (2,)
    assert outputs.step_halting_logits.shape == (3, 2)
    assert outputs.halting_benefit_logits.shape == (2,)
    assert outputs.move_criticality_logits.shape == (2,)
    assert outputs.step_halting_benefit_logits.shape == (3, 2)
    assert torch.equal(outputs.motif_logits, outputs.step_motif_logits[-1])
    assert torch.equal(outputs.policy_logits, outputs.step_policy_logits[-1])
    assert torch.equal(outputs.halting_logits, outputs.step_halting_logits[-1])
    assert torch.equal(outputs.halting_benefit_logits, outputs.step_halting_benefit_logits[-1])

    repeated_legal_mask = batch.legal_move_mask.unsqueeze(0).expand_as(outputs.step_policy_logits)
    assert torch.isfinite(outputs.step_policy_logits[repeated_legal_mask]).all()
    assert torch.isneginf(outputs.step_policy_logits[~repeated_legal_mask]).all()
    assert sum(isinstance(module, PlannerStep) for module in model.modules()) == 1
    assert not torch.allclose(outputs.step_policy_logits[0], outputs.step_policy_logits[-1])
    assert not torch.allclose(outputs.step_halting_logits[0], outputs.step_halting_logits[-1])
