import pytest
import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.data import build_pretrain_batch
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.training.pretrain import pretrain_step
from neuralchessengine.training.train_step import build_optimizer

_FENS = [
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
]


def test_pretrain_step_returns_finite_loss_and_updates_model() -> None:
    batch = build_pretrain_batch(_FENS, mask_probability=0.5, seed=7)
    model = RepresentationPretrainer(ModelConfig())
    optimizer = build_optimizer(model, learning_rate=1e-3)
    before = next(model.parameters()).detach().clone()

    metrics = pretrain_step(model, optimizer, batch, device=torch.device("cpu"))

    after = next(model.parameters()).detach()
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert not torch.equal(before, after)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for this device contract check")
def test_pretrain_step_requires_model_to_be_on_target_device() -> None:
    batch = build_pretrain_batch(_FENS, mask_probability=0.5, seed=7)
    model = RepresentationPretrainer(ModelConfig())
    optimizer = build_optimizer(model, learning_rate=1e-3)

    with pytest.raises(ValueError, match="pretrain_step expected model parameters on cuda"):
        pretrain_step(model, optimizer, batch, device=torch.device("cuda"))
