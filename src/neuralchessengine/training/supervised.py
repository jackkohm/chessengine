import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.eval.metrics import summarize_outputs
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.device import require_cuda
from neuralchessengine.training.train_step import build_optimizer, train_step


def run_smoke_train(num_steps: int = 4, batch_size: int = 2):
    device = require_cuda()
    batch = build_synthetic_trace_batch(batch_size=batch_size).to(device)
    model = RecurrentPlanner(ModelConfig()).to(device)
    optimizer = build_optimizer(model, learning_rate=1e-3)

    metrics = {}
    for _ in range(num_steps):
        metrics = train_step(model, optimizer, batch, device=device)

    model.eval()
    with torch.no_grad():
        outputs = model(batch.board)
        summary = summarize_outputs(outputs, batch)

    summary["loss"] = metrics["loss"]
    return summary
