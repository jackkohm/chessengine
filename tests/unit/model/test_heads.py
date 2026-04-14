import pytest
import torch

from neuralchessengine.board.move_vocab import MOVE_VOCAB
from neuralchessengine.data.trace_motifs import TACTICAL_MOTIF_DIM
from neuralchessengine.board.state import BoardBatch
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
    assert outputs.motif_logits.shape == (2, TACTICAL_MOTIF_DIM)


def test_policy_logits_finite_on_legal_moves() -> None:
    batch = build_synthetic_trace_batch(batch_size=2).board
    model = BaselinePlanner(ModelConfig())
    outputs = model(batch)
    assert torch.isfinite(outputs.policy_logits[batch.legal_move_mask]).all()


def test_learned_position_embedding_changes_token_sequence() -> None:
    """Without a position table, zeroing it would not change the embedder output."""
    batch = build_synthetic_trace_batch(batch_size=1).board
    model = BaselinePlanner(ModelConfig())
    with torch.no_grad():
        full = model.embedder(batch)
        saved = model.embedder.position_embed.weight.clone()
        model.embedder.position_embed.weight.zero_()
        no_pos = model.embedder(batch)
        model.embedder.position_embed.weight.copy_(saved)
    assert not torch.allclose(full, no_pos)


def test_terminal_position_raises_clear_error() -> None:
    model = BaselinePlanner(ModelConfig())
    board = BoardBatch(
        square_tokens=torch.zeros(1, 64, dtype=torch.long),
        global_features=torch.zeros(1, 15, dtype=torch.float32),
        legal_move_mask=torch.zeros(1, len(MOVE_VOCAB), dtype=torch.bool),
        history_tokens=torch.zeros(1, ModelConfig().history_len, dtype=torch.long),
        history_mask=torch.zeros(1, ModelConfig().history_len, dtype=torch.bool),
        history_irreversible=torch.zeros(1, ModelConfig().history_len, dtype=torch.bool),
    )
    with pytest.raises(ValueError, match="Policy head requires"):
        model(board)
