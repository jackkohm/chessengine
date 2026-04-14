from pathlib import Path

import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.data.search_trace_batch import build_search_trace_batch
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.device import require_cuda
from neuralchessengine.training.recurrent_planner_checkpoint import (
    save_recurrent_planner_checkpoint_if_requested,
)
from neuralchessengine.training.search_trace import search_trace_total_loss
from neuralchessengine.training.train_step import build_optimizer


def distill_step(model, optimizer, batch, device: torch.device):
    model.train()
    first_param = next(model.parameters(), None)
    same_type = first_param is None or first_param.device.type == device.type
    same_index = first_param is None or device.index is None or first_param.device.index == device.index
    if not (same_type and same_index):
        raise ValueError(
            f"distill_step expected model parameters on {device}, found {first_param.device}. "
            "Move the model to the target device before building the optimizer."
        )
    device_batch = batch.to(device)
    optimizer.zero_grad(set_to_none=True)
    outputs = model(device_batch.board)
    loss, metrics = search_trace_total_loss(outputs, device_batch)
    loss.backward()
    optimizer.step()
    return {name: float(value.cpu()) for name, value in metrics.items()}


def run_trace_distill(
    trace_path: str = "tests/fixtures/search_traces/sample_trace.jsonl",
    num_steps: int = 1,
    *,
    planner_checkpoint_path: str | Path | None = None,
):
    device = require_cuda()
    records = load_search_trace_records(Path(trace_path))
    num_recurrent_steps = len(records[0].snapshots)
    config = ModelConfig(num_recurrent_steps=num_recurrent_steps)
    batch = build_search_trace_batch(
        records,
        num_recurrent_steps=num_recurrent_steps,
        num_branches=config.num_branches,
        branch_continuation_buckets=config.branch_continuation_buckets,
    ).to(device)
    model = RecurrentPlanner(config).to(device)
    optimizer = build_optimizer(model, learning_rate=1e-3)

    metrics = {}
    for _ in range(num_steps):
        metrics = distill_step(model, optimizer, batch, device=device)

    save_recurrent_planner_checkpoint_if_requested(
        model,
        model_config=config,
        planner_checkpoint_path=planner_checkpoint_path,
    )
    return metrics
