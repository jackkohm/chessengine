# Search-Trace Distillation Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the first real file-backed search-trace distillation path so the recurrent planner can train against multi-budget engine traces instead of only synthetic in-memory fixtures.

**Architecture:** Keep the current board/model/training stack intact and add a new data path that loads JSONL search traces, collates them into recurrent step supervision, and runs a dedicated distillation train step on CUDA. This slice deliberately stops before branch generation, micro-planning, or self-play; it only closes the gap between the Plan A prototype and the `program.md` search-trace-distillation thesis.

**Tech Stack:** Python 3.12 in conda environment `chess`, PyTorch 2.x with CUDA, `python-chess`, `pytest`

**Command Convention:** Every Python command in this plan must run inside the `chess` environment. Prefer `conda run -n chess ...` so the environment requirement stays explicit and reproducible.

---

### Task 1: Add A File-Backed Search-Trace Schema And Loader

**Files:**
- Create: `tests/fixtures/search_traces/sample_trace.jsonl`
- Create: `src/neuralchessengine/data/search_trace.py`
- Test: `tests/unit/data/test_search_trace_loader.py`

- [ ] **Step 1: Write the failing trace-loader test**

```python
from pathlib import Path

from neuralchessengine.data.search_trace import load_search_trace_records


def test_load_search_trace_records_parses_multi_budget_jsonl_fixture() -> None:
    fixture_path = Path("tests/fixtures/search_traces/sample_trace.jsonl")

    records = load_search_trace_records(fixture_path)

    assert len(records) == 2
    assert records[0].fen == "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    assert [snapshot.budget for snapshot in records[0].snapshots] == [1, 2, 4]
    assert records[0].snapshots[0].ranked_moves[0] == "e7e5"
    assert records[0].snapshots[-1].ranked_moves[0] == "c7c5"
    assert records[1].snapshots[-1].ranked_moves[0] == "g2g3"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/data/test_search_trace_loader.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'neuralchessengine.data.search_trace'`

- [ ] **Step 3: Add the trace fixture and loader**

```json
{"fen":"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1","snapshots":[{"budget":1,"ranked_moves":["e7e5","c7c5","g8f6"]},{"budget":2,"ranked_moves":["c7c5","e7e5","g8f6"]},{"budget":4,"ranked_moves":["c7c5","e7e5","g8f6"]}],"wdl":[0.33,0.34,0.33],"move_quality":[0,0,0,0,1,0,0,0],"collapse":[0,1,0,0]}
{"fen":"6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1","snapshots":[{"budget":1,"ranked_moves":["g2g4","g2g3","f2f3"]},{"budget":2,"ranked_moves":["g2g3","g2g4","f2f3"]},{"budget":4,"ranked_moves":["g2g3","f2f3","g2g4"]}],"wdl":[0.10,0.80,0.10],"move_quality":[0,0,1,0,0,0,0,0],"collapse":[1,0,0,0]}
```

```python
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SearchSnapshot:
    budget: int
    ranked_moves: tuple[str, ...]


@dataclass(frozen=True)
class SearchTraceRecord:
    fen: str
    snapshots: tuple[SearchSnapshot, ...]
    wdl: tuple[float, float, float]
    move_quality: tuple[float, ...]
    collapse: tuple[float, ...]


def load_search_trace_records(path: Path) -> list[SearchTraceRecord]:
    records: list[SearchTraceRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = json.loads(line)
            records.append(
                SearchTraceRecord(
                    fen=payload["fen"],
                    snapshots=tuple(
                        SearchSnapshot(
                            budget=int(snapshot["budget"]),
                            ranked_moves=tuple(snapshot["ranked_moves"]),
                        )
                        for snapshot in payload["snapshots"]
                    ),
                    wdl=tuple(payload["wdl"]),
                    move_quality=tuple(payload["move_quality"]),
                    collapse=tuple(payload["collapse"]),
                )
            )
    return records
```

- [ ] **Step 4: Run the loader test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/data/test_search_trace_loader.py -v`

Expected: PASS.

- [ ] **Step 5: Commit if explicitly requested**

```bash
git add tests/fixtures/search_traces/sample_trace.jsonl src/neuralchessengine/data/search_trace.py tests/unit/data/test_search_trace_loader.py
git commit -m "feat: add file-backed search trace loader"
```

### Task 2: Collate Search Traces Into Recurrent Distillation Batches

**Files:**
- Create: `src/neuralchessengine/data/search_trace_batch.py`
- Modify: `src/neuralchessengine/data/__init__.py`
- Test: `tests/unit/data/test_search_trace_batch.py`

- [ ] **Step 1: Write the failing batch-collation test**

```python
from pathlib import Path

from neuralchessengine.board.move_vocab import move_to_index
from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.data.search_trace_batch import build_search_trace_batch


def test_build_search_trace_batch_aligns_budget_steps_and_derives_targets() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))

    batch = build_search_trace_batch(records, num_recurrent_steps=3)

    assert batch.board.square_tokens.shape == (2, 64)
    assert batch.step_policy_targets.shape == (3, 2, batch.policy_targets.shape[1])
    assert batch.policy_targets.shape == (2, batch.step_policy_targets.shape[-1])
    assert int(batch.step_policy_targets[0, 0].argmax().item()) == move_to_index("e7e5")
    assert int(batch.policy_targets[0].argmax().item()) == move_to_index("c7c5")
    assert batch.uncertainty_targets.tolist() == [0.5, 0.5]
    assert batch.halting_targets.tolist() == [1.0, 1.0]
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/data/test_search_trace_batch.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'neuralchessengine.data.search_trace_batch'`

- [ ] **Step 3: Add the batch dataclass and collation helper**

```python
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from neuralchessengine.board.encoding import encode_fens
from neuralchessengine.board.move_vocab import MOVE_VOCAB, move_to_index
from neuralchessengine.board.state import BoardBatch
from neuralchessengine.data.search_trace import SearchTraceRecord


@dataclass(frozen=True)
class SearchTraceBatch:
    board: BoardBatch
    policy_targets: torch.Tensor
    step_policy_targets: torch.Tensor
    wdl_targets: torch.Tensor
    move_quality_targets: torch.Tensor
    collapse_targets: torch.Tensor
    uncertainty_targets: torch.Tensor
    halting_targets: torch.Tensor

    def to(self, device: torch.device) -> "SearchTraceBatch":
        return SearchTraceBatch(
            board=self.board.to(device),
            policy_targets=self.policy_targets.to(device),
            step_policy_targets=self.step_policy_targets.to(device),
            wdl_targets=self.wdl_targets.to(device),
            move_quality_targets=self.move_quality_targets.to(device),
            collapse_targets=self.collapse_targets.to(device),
            uncertainty_targets=self.uncertainty_targets.to(device),
            halting_targets=self.halting_targets.to(device),
        )


def _one_hot(indices: list[int]) -> torch.Tensor:
    return F.one_hot(torch.tensor(indices, dtype=torch.long), num_classes=len(MOVE_VOCAB)).to(torch.float32)


def _selected_snapshots(record: SearchTraceRecord, num_recurrent_steps: int):
    selected = record.snapshots[:num_recurrent_steps]
    budgets = [snapshot.budget for snapshot in selected]
    if budgets != sorted(budgets) or len(set(budgets)) != len(budgets):
        raise ValueError("search trace snapshots must have strictly increasing budgets")
    return selected


def _validate_budget_schedule(records: list[SearchTraceRecord], num_recurrent_steps: int):
    expected = tuple(snapshot.budget for snapshot in _selected_snapshots(records[0], num_recurrent_steps))
    for record in records[1:]:
        current = tuple(snapshot.budget for snapshot in _selected_snapshots(record, num_recurrent_steps))
        if current != expected:
            raise ValueError("every search trace record must share the same selected budget schedule")
    return expected


def _derive_uncertainty_targets(selected_snapshots) -> torch.Tensor:
    values = []
    for snapshots in selected_snapshots:
        top_moves = [snapshot.ranked_moves[0] for snapshot in snapshots]
        changes = sum(previous != current for previous, current in zip(top_moves, top_moves[1:]))
        values.append(changes / max(1, len(top_moves) - 1))
    return torch.tensor(values, dtype=torch.float32)


def _derive_halting_targets(selected_snapshots) -> torch.Tensor:
    values = []
    for snapshots in selected_snapshots:
        if len(snapshots) < 2:
            values.append(1.0)
        else:
            values.append(float(snapshots[-1].ranked_moves[0] == snapshots[-2].ranked_moves[0]))
    return torch.tensor(values, dtype=torch.float32)


def build_search_trace_batch(records: list[SearchTraceRecord], num_recurrent_steps: int) -> SearchTraceBatch:
    if not records:
        raise ValueError("build_search_trace_batch requires at least one record")
    if any(len(record.snapshots) < num_recurrent_steps for record in records):
        raise ValueError("every search trace record must provide enough budget snapshots")

    _validate_budget_schedule(records, num_recurrent_steps)
    selected_snapshots = [_selected_snapshots(record, num_recurrent_steps) for record in records]
    board = encode_fens([record.fen for record in records])
    step_policy_targets = []
    for step_idx in range(num_recurrent_steps):
        indices = [move_to_index(snapshots[step_idx].ranked_moves[0]) for snapshots in selected_snapshots]
        step_policy_targets.append(_one_hot(indices))

    return SearchTraceBatch(
        board=board,
        policy_targets=step_policy_targets[-1],
        step_policy_targets=torch.stack(step_policy_targets, dim=0),
        wdl_targets=torch.tensor([record.wdl for record in records], dtype=torch.float32),
        move_quality_targets=torch.tensor([record.move_quality for record in records], dtype=torch.float32),
        collapse_targets=torch.tensor([record.collapse for record in records], dtype=torch.float32),
        uncertainty_targets=_derive_uncertainty_targets(selected_snapshots),
        halting_targets=_derive_halting_targets(selected_snapshots),
    )
```

```python
from neuralchessengine.data.search_trace import SearchTraceRecord, SearchSnapshot, load_search_trace_records
from neuralchessengine.data.search_trace_batch import SearchTraceBatch, build_search_trace_batch

__all__ = [
    "SearchSnapshot",
    "SearchTraceRecord",
    "SearchTraceBatch",
    "build_search_trace_batch",
    "load_search_trace_records",
]
```

- [ ] **Step 4: Run the batch-collation test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/data/test_search_trace_batch.py -v`

Expected: PASS.

- [ ] **Step 5: Commit if explicitly requested**

```bash
git add src/neuralchessengine/data/search_trace_batch.py src/neuralchessengine/data/__init__.py tests/unit/data/test_search_trace_batch.py
git commit -m "feat: add recurrent search trace batches"
```

### Task 3: Add Search-Trace Distillation Losses

**Files:**
- Create: `src/neuralchessengine/training/search_trace.py`
- Test: `tests/unit/training/test_search_trace_losses.py`

- [ ] **Step 1: Write the failing trace-loss test**

```python
from types import SimpleNamespace

import torch

from neuralchessengine.training.search_trace import recurrent_policy_loss, search_trace_total_loss


def test_search_trace_total_loss_is_finite_and_reports_component_sum() -> None:
    outputs = SimpleNamespace(
        policy_logits=torch.tensor([[2.0, 0.0, float("-inf")]], dtype=torch.float32),
        step_policy_logits=torch.tensor(
            [
                [[1.0, 0.0, float("-inf")]],
                [[2.0, 0.0, float("-inf")]],
                [[3.0, 0.0, float("-inf")]],
            ],
            dtype=torch.float32,
        ),
        wdl_logits=torch.tensor([[0.2, -0.1, 0.0]], dtype=torch.float32),
        move_quality_logits=torch.tensor([[0.1, 0.9]], dtype=torch.float32),
        collapse_logits=torch.tensor([[0.6, -0.6]], dtype=torch.float32),
        uncertainty=torch.tensor([0.25], dtype=torch.float32),
        halting_logits=torch.tensor([0.1], dtype=torch.float32),
    )
    batch = SimpleNamespace(
        policy_targets=torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32),
        step_policy_targets=torch.tensor(
            [
                [[1.0, 0.0, 0.0]],
                [[1.0, 0.0, 0.0]],
                [[1.0, 0.0, 0.0]],
            ],
            dtype=torch.float32,
        ),
        wdl_targets=torch.tensor([[0.7, 0.2, 0.1]], dtype=torch.float32),
        move_quality_targets=torch.tensor([[0.0, 1.0]], dtype=torch.float32),
        collapse_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        uncertainty_targets=torch.tensor([0.5], dtype=torch.float32),
        halting_targets=torch.tensor([1.0], dtype=torch.float32),
    )

    step_policy = recurrent_policy_loss(outputs.step_policy_logits, batch.step_policy_targets)
    loss, metrics = search_trace_total_loss(outputs, batch)

    component_sum = (
        metrics["policy_loss"]
        + metrics["step_policy_loss"]
        + metrics["wdl_loss"]
        + metrics["move_quality_loss"]
        + metrics["collapse_loss"]
        + metrics["uncertainty_loss"]
        + metrics["halting_loss"]
    )

    assert torch.isfinite(step_policy)
    assert torch.isfinite(loss)
    assert torch.allclose(loss.detach(), component_sum)
    assert torch.allclose(metrics["loss"], component_sum)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/training/test_search_trace_losses.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'neuralchessengine.training.search_trace'`

- [ ] **Step 3: Add the trace-distillation loss helpers**

```python
import torch
import torch.nn.functional as F

from neuralchessengine.training.losses import soft_cross_entropy


def recurrent_policy_loss(step_policy_logits: torch.Tensor, step_policy_targets: torch.Tensor) -> torch.Tensor:
    if step_policy_logits.shape[0] <= 1:
        return torch.zeros((), device=step_policy_logits.device, dtype=step_policy_logits.dtype)
    losses = [
        soft_cross_entropy(step_policy_logits[step_idx], step_policy_targets[step_idx])
        for step_idx in range(step_policy_logits.shape[0] - 1)
    ]
    return torch.stack(losses).mean()


def search_trace_total_loss(outputs, batch):
    policy = soft_cross_entropy(outputs.policy_logits, batch.policy_targets)
    step_policy = recurrent_policy_loss(outputs.step_policy_logits, batch.step_policy_targets)
    wdl = soft_cross_entropy(outputs.wdl_logits, batch.wdl_targets)
    move_quality = soft_cross_entropy(outputs.move_quality_logits, batch.move_quality_targets)
    collapse = soft_cross_entropy(outputs.collapse_logits, batch.collapse_targets)
    uncertainty = F.mse_loss(outputs.uncertainty, batch.uncertainty_targets)
    halting = F.binary_cross_entropy_with_logits(outputs.halting_logits, batch.halting_targets)
    loss = policy + step_policy + wdl + move_quality + collapse + uncertainty + halting
    return loss, {
        "loss": loss.detach(),
        "policy_loss": policy.detach(),
        "step_policy_loss": step_policy.detach(),
        "wdl_loss": wdl.detach(),
        "move_quality_loss": move_quality.detach(),
        "collapse_loss": collapse.detach(),
        "uncertainty_loss": uncertainty.detach(),
        "halting_loss": halting.detach(),
    }
```

- [ ] **Step 4: Run the trace-loss test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/training/test_search_trace_losses.py -v`

Expected: PASS.

- [ ] **Step 5: Commit if explicitly requested**

```bash
git add src/neuralchessengine/training/search_trace.py tests/unit/training/test_search_trace_losses.py
git commit -m "feat: add search trace distillation losses"
```

### Task 4: Add A CUDA Smoke Distillation Loop For Real Search Traces

**Files:**
- Create: `src/neuralchessengine/training/distill_step.py`
- Create: `scripts/run_trace_distill.py`
- Test: `tests/integration/test_trace_distill.py`

- [ ] **Step 1: Write the failing distillation integration test**

```python
def test_trace_distillation_runs_one_step_on_fixture() -> None:
    from neuralchessengine.training.distill_step import run_trace_distill

    metrics = run_trace_distill(num_steps=1)

    assert metrics["loss"] > 0.0
    assert metrics["step_policy_loss"] > 0.0
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/integration/test_trace_distill.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'neuralchessengine.training.distill_step'`

- [ ] **Step 3: Add the distillation step and script entrypoint**

```python
from pathlib import Path

import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.data.search_trace_batch import build_search_trace_batch
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.device import require_cuda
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
):
    device = require_cuda()
    records = load_search_trace_records(Path(trace_path))
    num_recurrent_steps = len(records[0].snapshots)
    batch = build_search_trace_batch(records, num_recurrent_steps=num_recurrent_steps).to(device)
    model = RecurrentPlanner(ModelConfig(num_recurrent_steps=num_recurrent_steps)).to(device)
    optimizer = build_optimizer(model, learning_rate=1e-3)

    metrics = {}
    for _ in range(num_steps):
        metrics = distill_step(model, optimizer, batch, device=device)
    return metrics
```

```python
from neuralchessengine.training.distill_step import run_trace_distill


def main() -> None:
    print(run_trace_distill())


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the distillation smoke path to verify it passes**

Run: `conda run -n chess python -m pytest tests/integration/test_trace_distill.py -v && conda run -n chess python scripts/run_trace_distill.py`

Expected: PASS and the script prints a metrics dictionary containing `loss` and `step_policy_loss`.

- [ ] **Step 5: Commit if explicitly requested**

```bash
git add src/neuralchessengine/training/distill_step.py scripts/run_trace_distill.py tests/integration/test_trace_distill.py
git commit -m "feat: add search trace distillation smoke loop"
```
