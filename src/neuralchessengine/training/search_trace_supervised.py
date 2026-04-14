from pathlib import Path

import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.data.search_trace_supervised import load_search_trace_supervised_batch
from neuralchessengine.eval.metrics import summarize_outputs
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.device import require_cuda
from neuralchessengine.training.recurrent_planner_checkpoint import (
    save_recurrent_planner_checkpoint_if_requested,
)
from neuralchessengine.training.train_step import build_optimizer, train_step


DEFAULT_SMOKE_TRACE_PATH = Path("tests/fixtures/search_traces/sample_trace.jsonl")


def run_search_trace_supervised_smoke(
    num_steps: int = 4,
    trace_path: Path = DEFAULT_SMOKE_TRACE_PATH,
    *,
    model_config: ModelConfig | None = None,
    planner_checkpoint_path: str | Path | None = None,
):
    device = require_cuda()
    if model_config is None:
        records = load_search_trace_records(trace_path)
        if not records:
            raise ValueError("run_search_trace_supervised_smoke requires at least one trace record")
        cfg = ModelConfig(num_recurrent_steps=len(records[0].snapshots))
    else:
        cfg = model_config
    batch = load_search_trace_supervised_batch(trace_path).to(device)
    model = RecurrentPlanner(cfg).to(device)
    optimizer = build_optimizer(model, learning_rate=1e-3)

    metrics = {}
    for _ in range(num_steps):
        metrics = train_step(model, optimizer, batch, device=device)

    save_recurrent_planner_checkpoint_if_requested(
        model,
        model_config=cfg,
        planner_checkpoint_path=planner_checkpoint_path,
    )

    model.eval()
    with torch.no_grad():
        outputs = model(batch.board)
        summary = summarize_outputs(outputs, batch)

    summary["loss"] = metrics["loss"]
    summary["top_n_ranking_loss"] = metrics["top_n_ranking_loss"]
    return summary
