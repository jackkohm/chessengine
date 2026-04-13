# Search Sensitivity Heads Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the recurrent chess model so it predicts per-move rank stability and improvement potential from multi-budget search traces, not just a flat policy and scalar uncertainty.

**Architecture:** Keep the current recurrent planner and search-trace data path, and add two new per-move supervision channels derived from budget-to-budget move-rank evolution. The model will expose dense move-vocabulary logits for stability and improvement, the trace batch will carry dense sparse targets for them, and the trace-distillation loss will train those heads only on legal moves.

**Tech Stack:** Python 3.12 in conda environment `chess`, PyTorch 2.x with CUDA, `python-chess`, `pytest`

**Command Convention:** Every Python command in this plan must run inside the `chess` environment. Prefer `conda run -n chess ...` so the environment requirement stays explicit and reproducible.

---

### Task 1: Derive Per-Move Stability And Improvement Targets From Search Traces

**Files:**
- Modify: `src/neuralchessengine/data/search_trace_batch.py`
- Test: `tests/unit/data/test_search_sensitivity_targets.py`

- [ ] **Step 1: Write the failing target-derivation test**

```python
from pathlib import Path

from neuralchessengine.board.move_vocab import move_to_index
from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.data.search_trace_batch import build_search_trace_batch


def test_search_trace_batch_derives_sparse_stability_and_improvement_targets() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))

    batch = build_search_trace_batch(records, num_recurrent_steps=3)

    c7c5 = move_to_index("c7c5")
    e7e5 = move_to_index("e7e5")
    g2g3 = move_to_index("g2g3")
    g2g4 = move_to_index("g2g4")

    assert batch.rank_stability_targets.shape == batch.policy_targets.shape
    assert batch.improvement_targets.shape == batch.policy_targets.shape
    assert float(batch.improvement_targets[0, c7c5]) == 1.0
    assert float(batch.rank_stability_targets[0, c7c5]) == 1.0
    assert float(batch.rank_stability_targets[0, e7e5]) == 0.0
    assert float(batch.improvement_targets[1, g2g3]) == 1.0
    assert float(batch.rank_stability_targets[1, g2g4]) == 0.0
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/data/test_search_sensitivity_targets.py -v`

Expected: FAIL because `SearchTraceBatch` does not yet expose `rank_stability_targets` or `improvement_targets`

- [ ] **Step 3: Add dense sparse-target derivation to the trace batch**

```python
@dataclass(frozen=True)
class SearchTraceBatch:
    board: BoardBatch
    policy_targets: torch.Tensor
    step_policy_targets: torch.Tensor
    search_sensitivity_mask: torch.Tensor
    rank_stability_targets: torch.Tensor
    improvement_targets: torch.Tensor
    wdl_targets: torch.Tensor
    move_quality_targets: torch.Tensor
    collapse_targets: torch.Tensor
    uncertainty_targets: torch.Tensor
    halting_targets: torch.Tensor
```

```python
def _rank_map(snapshots) -> list[dict[str, int]]:
    return [{move: rank for rank, move in enumerate(snapshot.ranked_moves)} for snapshot in snapshots]


def _derive_rank_stability_targets(selected_snapshots) -> torch.Tensor:
    dense_targets = []
    for snapshots in selected_snapshots:
        ranks = _rank_map(snapshots)
        target = torch.zeros(len(MOVE_VOCAB), dtype=torch.float32)
        tracked_moves = set().union(*[set(rank_map) for rank_map in ranks])
        for move in tracked_moves:
            first_rank = ranks[0].get(move, len(MOVE_VOCAB))
            final_rank = ranks[-1].get(move, len(MOVE_VOCAB))
            previous_rank = ranks[-2].get(move, len(MOVE_VOCAB)) if len(ranks) > 1 else final_rank
            target[move_to_index(move)] = float(final_rank == previous_rank and final_rank <= first_rank)
        dense_targets.append(target)
    return torch.stack(dense_targets, dim=0)


def _derive_improvement_targets(selected_snapshots) -> torch.Tensor:
    dense_targets = []
    for snapshots in selected_snapshots:
        ranks = _rank_map(snapshots)
        target = torch.zeros(len(MOVE_VOCAB), dtype=torch.float32)
        tracked_moves = set().union(*[set(rank_map) for rank_map in ranks])
        for move in tracked_moves:
            first_rank = ranks[0].get(move, len(MOVE_VOCAB))
            best_later_rank = min(rank_map.get(move, len(MOVE_VOCAB)) for rank_map in ranks[1:])
            target[move_to_index(move)] = float(best_later_rank < first_rank)
        dense_targets.append(target)
    return torch.stack(dense_targets, dim=0)


def _derive_search_sensitivity_mask(selected_snapshots) -> torch.Tensor:
    dense_masks = []
    for snapshots in selected_snapshots:
        mask = torch.zeros(len(MOVE_VOCAB), dtype=torch.bool)
        tracked_moves = set().union(*[set(snapshot.ranked_moves) for snapshot in snapshots])
        for move in tracked_moves:
            mask[move_to_index(move)] = True
        dense_masks.append(mask)
    return torch.stack(dense_masks, dim=0)
```

- [ ] **Step 4: Run the target-derivation test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/data/test_search_sensitivity_targets.py -v`

Expected: PASS.

- [ ] **Step 5: Commit if explicitly requested**

```bash
git add src/neuralchessengine/data/search_trace_batch.py tests/unit/data/test_search_sensitivity_targets.py
git commit -m "feat: derive search sensitivity targets"
```

### Task 2: Add Rank-Stability And Improvement Heads To The Planner

**Files:**
- Modify: `src/neuralchessengine/model/heads.py`
- Modify: `src/neuralchessengine/model/recurrent.py`
- Test: `tests/unit/model/test_search_sensitivity_heads.py`

- [ ] **Step 1: Write the failing head-shape test**

```python
from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.model.recurrent import RecurrentPlanner


def test_recurrent_planner_emits_search_sensitivity_logits() -> None:
    board = build_synthetic_trace_batch(batch_size=2).board
    model = RecurrentPlanner(ModelConfig(num_recurrent_steps=3))

    outputs = model(board)

    assert outputs.rank_stability_logits.shape == (2, board.legal_move_mask.shape[1])
    assert outputs.improvement_logits.shape == (2, board.legal_move_mask.shape[1])
    assert outputs.step_rank_stability_logits.shape == (3, 2, board.legal_move_mask.shape[1])
    assert outputs.step_improvement_logits.shape == (3, 2, board.legal_move_mask.shape[1])
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/model/test_search_sensitivity_heads.py -v`

Expected: FAIL because `PlannerOutputs` / `RecurrentOutputs` do not yet expose the new logits

- [ ] **Step 3: Add the new per-move heads and recurrent outputs**

```python
@dataclass(frozen=True)
class PlannerOutputs:
    policy_logits: torch.Tensor
    rank_stability_logits: torch.Tensor
    improvement_logits: torch.Tensor
    wdl_logits: torch.Tensor
    move_quality_logits: torch.Tensor
    collapse_logits: torch.Tensor
    uncertainty: torch.Tensor
    halting_logits: torch.Tensor
```

```python
class OutputHeads(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.policy_head = nn.Linear(config.d_model, config.move_vocab_size)
        self.rank_stability_head = nn.Linear(config.d_model, config.move_vocab_size)
        self.improvement_head = nn.Linear(config.d_model, config.move_vocab_size)
        self.wdl_head = nn.Linear(config.d_model, 3)
        self.move_quality_head = nn.Linear(config.d_model, config.move_quality_bins)
        self.collapse_head = nn.Linear(config.d_model, config.collapse_bins)
        self.uncertainty_head = nn.Linear(config.d_model, 1)
        self.halting_head = nn.Linear(config.d_model, 1)

    def forward(self, pooled, legal_move_mask) -> PlannerOutputs:
        if not legal_move_mask.any(dim=-1).all():
            raise ValueError(
                "Policy head requires at least one legal move in every batch row; "
                "terminal or zero-move positions must be filtered or handled before forward."
            )
        raw_policy = self.policy_head(pooled)
        masked_policy = raw_policy.masked_fill(~legal_move_mask, float("-inf"))
        rank_stability = self.rank_stability_head(pooled)
        improvement = self.improvement_head(pooled)
        return PlannerOutputs(
            policy_logits=masked_policy,
            rank_stability_logits=rank_stability,
            improvement_logits=improvement,
            wdl_logits=self.wdl_head(pooled),
            move_quality_logits=self.move_quality_head(pooled),
            collapse_logits=self.collapse_head(pooled),
            uncertainty=torch.nn.functional.softplus(self.uncertainty_head(pooled)).squeeze(-1),
            halting_logits=self.halting_head(pooled).squeeze(-1),
        )
```

```python
@dataclass(frozen=True)
class RecurrentOutputs:
    policy_logits: torch.Tensor
    rank_stability_logits: torch.Tensor
    improvement_logits: torch.Tensor
    wdl_logits: torch.Tensor
    move_quality_logits: torch.Tensor
    collapse_logits: torch.Tensor
    uncertainty: torch.Tensor
    halting_logits: torch.Tensor
    step_policy_logits: torch.Tensor
    step_rank_stability_logits: torch.Tensor
    step_improvement_logits: torch.Tensor
    step_halting_logits: torch.Tensor
```

- [ ] **Step 4: Run the head-shape test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/model/test_search_sensitivity_heads.py -v`

Expected: PASS.

- [ ] **Step 5: Commit if explicitly requested**

```bash
git add src/neuralchessengine/model/heads.py src/neuralchessengine/model/recurrent.py tests/unit/model/test_search_sensitivity_heads.py
git commit -m "feat: add search sensitivity heads"
```

### Task 3: Train The New Heads On Legal Moves Only

**Files:**
- Modify: `src/neuralchessengine/training/search_trace.py`
- Test: `tests/unit/training/test_search_sensitivity_losses.py`

- [ ] **Step 1: Write the failing loss test**

```python
from types import SimpleNamespace

import torch

from neuralchessengine.training.search_trace import masked_binary_logits_loss, search_trace_total_loss


def test_search_trace_total_loss_reports_search_sensitivity_components() -> None:
    logits = torch.tensor([[2.0, -1.0, 0.5]], dtype=torch.float32)
    targets = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32)
    legal = torch.tensor([[True, False, True]])

    masked = masked_binary_logits_loss(logits, targets, legal)

    outputs = SimpleNamespace(
        policy_logits=torch.tensor([[2.0, 0.0, float("-inf")]], dtype=torch.float32),
        step_policy_logits=torch.tensor([[[1.0, 0.0, float("-inf")]], [[2.0, 0.0, float("-inf")]]], dtype=torch.float32),
        rank_stability_logits=logits,
        improvement_logits=logits,
        wdl_logits=torch.tensor([[0.2, -0.1, 0.0]], dtype=torch.float32),
        move_quality_logits=torch.tensor([[0.1, 0.9]], dtype=torch.float32),
        collapse_logits=torch.tensor([[0.6, -0.6]], dtype=torch.float32),
        uncertainty=torch.tensor([0.25], dtype=torch.float32),
        halting_logits=torch.tensor([0.1], dtype=torch.float32),
    )
    batch = SimpleNamespace(
        board=SimpleNamespace(legal_move_mask=legal),
        policy_targets=torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32),
        step_policy_targets=torch.tensor([[[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]], dtype=torch.float32),
        rank_stability_targets=targets,
        improvement_targets=targets,
        wdl_targets=torch.tensor([[0.7, 0.2, 0.1]], dtype=torch.float32),
        move_quality_targets=torch.tensor([[0.0, 1.0]], dtype=torch.float32),
        collapse_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        uncertainty_targets=torch.tensor([0.5], dtype=torch.float32),
        halting_targets=torch.tensor([1.0], dtype=torch.float32),
    )

    loss, metrics = search_trace_total_loss(outputs, batch)

    assert torch.isfinite(masked)
    assert torch.isfinite(loss)
    assert "rank_stability_loss" in metrics
    assert "improvement_loss" in metrics
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/training/test_search_sensitivity_losses.py -v`

Expected: FAIL because the masked binary loss helper and metric keys do not exist yet

- [ ] **Step 3: Add legal-move-masked BCE losses for the new heads**

```python
def masked_binary_logits_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    legal_move_mask: torch.Tensor,
    supervision_mask: torch.Tensor,
) -> torch.Tensor:
    active_mask = legal_move_mask & supervision_mask
    legal_logits = logits[active_mask]
    legal_targets = targets[active_mask]
    if legal_logits.numel() == 0:
        raise ValueError("masked_binary_logits_loss requires at least one supervised legal move")
    return F.binary_cross_entropy_with_logits(legal_logits, legal_targets)


def search_trace_total_loss(outputs, batch):
    policy = soft_cross_entropy(outputs.policy_logits, batch.policy_targets)
    step_policy = recurrent_policy_loss(outputs.step_policy_logits, batch.step_policy_targets)
    rank_stability = masked_binary_logits_loss(
        outputs.rank_stability_logits,
        batch.rank_stability_targets,
        batch.board.legal_move_mask,
        batch.search_sensitivity_mask,
    )
    improvement = masked_binary_logits_loss(
        outputs.improvement_logits,
        batch.improvement_targets,
        batch.board.legal_move_mask,
        batch.search_sensitivity_mask,
    )
    wdl = soft_cross_entropy(outputs.wdl_logits, batch.wdl_targets)
    move_quality = soft_cross_entropy(outputs.move_quality_logits, batch.move_quality_targets)
    collapse = soft_cross_entropy(outputs.collapse_logits, batch.collapse_targets)
    uncertainty = F.mse_loss(outputs.uncertainty, batch.uncertainty_targets)
    halting = F.binary_cross_entropy_with_logits(outputs.halting_logits, batch.halting_targets)
    loss = policy + step_policy + rank_stability + improvement + wdl + move_quality + collapse + uncertainty + halting
    return loss, {
        "loss": loss.detach(),
        "policy_loss": policy.detach(),
        "step_policy_loss": step_policy.detach(),
        "rank_stability_loss": rank_stability.detach(),
        "improvement_loss": improvement.detach(),
        "wdl_loss": wdl.detach(),
        "move_quality_loss": move_quality.detach(),
        "collapse_loss": collapse.detach(),
        "uncertainty_loss": uncertainty.detach(),
        "halting_loss": halting.detach(),
    }
```

- [ ] **Step 4: Run the loss test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/training/test_search_sensitivity_losses.py -v`

Expected: PASS.

- [ ] **Step 5: Commit if explicitly requested**

```bash
git add src/neuralchessengine/training/search_trace.py tests/unit/training/test_search_sensitivity_losses.py
git commit -m "feat: train search sensitivity heads"
```

### Task 4: Verify The CUDA Distillation Loop Carries The New Metrics

**Files:**
- Modify: `tests/integration/test_trace_distill.py`
- Modify: `scripts/run_trace_distill.py` (only if needed for output clarity)

- [ ] **Step 1: Write the failing integration assertion**

```python
def test_trace_distillation_runs_one_step_on_fixture() -> None:
    from neuralchessengine.training.distill_step import run_trace_distill

    metrics = run_trace_distill(num_steps=1)

    assert metrics["loss"] > 0.0
    assert metrics["step_policy_loss"] > 0.0
    assert metrics["rank_stability_loss"] > 0.0
    assert metrics["improvement_loss"] > 0.0
```

- [ ] **Step 2: Run the integration test to verify it fails**

Run: `conda run -n chess python -m pytest tests/integration/test_trace_distill.py -v`

Expected: FAIL because the distillation metrics do not yet include the new head losses

- [ ] **Step 3: Propagate the new metrics through the existing smoke loop**

```python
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

- [ ] **Step 4: Run the final verification commands**

Run: `conda run -n chess python -m pytest tests/unit/data/test_search_sensitivity_targets.py tests/unit/model/test_search_sensitivity_heads.py tests/unit/training/test_search_sensitivity_losses.py tests/integration/test_trace_distill.py -v && conda run -n chess python -m pytest tests/ -v && conda run -n chess python scripts/run_trace_distill.py`

Expected: PASS, the full suite remains green, and the script prints a metrics dictionary containing `loss`, `step_policy_loss`, `rank_stability_loss`, and `improvement_loss`.

- [ ] **Step 5: Commit if explicitly requested**

```bash
git add tests/integration/test_trace_distill.py
git commit -m "feat: distill search sensitivity metrics"
```
