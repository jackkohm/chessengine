# Branch Uncertainty Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the structured branch generator with an explicit branch-uncertainty prediction head trained from branch-local WDL entropy.

**Architecture:** Build directly on the existing branch-WDL path. `build_search_trace_batch()` will derive normalized entropy targets from `branch_wdl_targets`, the planner will emit one positive branch-uncertainty scalar per branch slot, and `search_trace_total_loss()` will regress those predictions with an MSE component alongside the current branch move/reply/hazard/WDL losses.

**Tech Stack:** Python 3.12 in conda environment `chess`, PyTorch 2.x with CUDA, `python-chess`, `pytest`

---

### Task 1: Derive Branch Uncertainty Targets From Branch WDL

**Files:**
- Modify: `src/neuralchessengine/data/search_trace_batch.py`
- Test: `tests/unit/data/test_branch_uncertainty_targets.py`

- [ ] **Step 1: Write the failing branch-uncertainty target test**

```python
from pathlib import Path

import math

from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.data.search_trace_batch import build_search_trace_batch


def test_search_trace_batch_derives_branch_uncertainty_from_branch_wdl_entropy() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))

    batch = build_search_trace_batch(records, num_recurrent_steps=3)

    expected = -(0.36 * math.log(0.36) + 0.33 * math.log(0.33) + 0.31 * math.log(0.31)) / math.log(3.0)
    assert batch.branch_uncertainty_targets.shape == (2, 2)
    assert batch.branch_uncertainty_targets[0, 0].item() == pytest.approx(expected)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/data/test_branch_uncertainty_targets.py -v`

Expected: FAIL because `SearchTraceBatch` does not yet expose branch uncertainty targets.

- [ ] **Step 3: Add branch uncertainty target derivation**

```python
def _branch_uncertainty_targets(branch_wdl_targets: torch.Tensor) -> torch.Tensor:
    safe_targets = branch_wdl_targets.clamp_min(1e-8)
    entropy = -(safe_targets * safe_targets.log()).sum(dim=-1)
    return entropy / math.log(3.0)
```

```python
@dataclass(frozen=True)
class SearchTraceBatch:
    # existing fields...
    branch_wdl_targets: torch.Tensor
    branch_uncertainty_targets: torch.Tensor
```

```python
return SearchTraceBatch(
    # existing fields...
    branch_wdl_targets=branch_wdl_targets,
    branch_uncertainty_targets=_branch_uncertainty_targets(branch_wdl_targets),
    # existing fields...
)
```

- [ ] **Step 4: Run the target test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/data/test_branch_uncertainty_targets.py -v`

Expected: PASS.

### Task 2: Add A Branch-Uncertainty Head To The Planner

**Files:**
- Modify: `src/neuralchessengine/model/heads.py`
- Modify: `src/neuralchessengine/model/recurrent.py`
- Test: `tests/unit/model/test_branch_uncertainty_head.py`

- [ ] **Step 1: Write the failing branch-head test**

```python
from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.model.recurrent import RecurrentPlanner


def test_recurrent_planner_emits_branch_uncertainty() -> None:
    board = build_synthetic_trace_batch(batch_size=2).board
    model = RecurrentPlanner(ModelConfig(num_recurrent_steps=3, num_branches=2))

    outputs = model(board)

    assert outputs.branch_uncertainty.shape == (2, 2)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/model/test_branch_uncertainty_head.py -v`

Expected: FAIL because the planner does not yet expose branch uncertainty.

- [ ] **Step 3: Add the branch-uncertainty head**

```python
@dataclass(frozen=True)
class PlannerOutputs:
    # existing fields...
    branch_uncertainty: torch.Tensor
```

```python
class OutputHeads(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        # existing heads...
        self.branch_uncertainty_head = nn.Linear(config.d_model, config.num_branches)

    def forward(self, pooled, legal_move_mask) -> PlannerOutputs:
        return PlannerOutputs(
            # existing outputs...
            branch_uncertainty=torch.nn.functional.softplus(self.branch_uncertainty_head(pooled)),
        )
```

- [ ] **Step 4: Run the branch-head test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/model/test_branch_uncertainty_head.py -v`

Expected: PASS.

### Task 3: Train Branch Uncertainty In Trace Distillation

**Files:**
- Modify: `src/neuralchessengine/training/search_trace.py`
- Modify: `tests/unit/training/test_branch_reply_losses.py`
- Modify: `tests/integration/test_trace_distill.py`
- Test: `tests/unit/training/test_branch_uncertainty_loss.py`

- [ ] **Step 1: Write the failing branch-uncertainty loss test**

```python
from types import SimpleNamespace

import torch

from neuralchessengine.training.search_trace import search_trace_total_loss


def test_search_trace_total_loss_reports_branch_uncertainty_component() -> None:
    outputs = SimpleNamespace(
        policy_logits=torch.tensor([[2.0, 0.0, float("-inf")]], dtype=torch.float32),
        step_policy_logits=torch.tensor([[[1.0, 0.0, float("-inf")]], [[2.0, 0.0, float("-inf")]]], dtype=torch.float32),
        rank_stability_logits=torch.tensor([[2.0, -1.0, 0.5]], dtype=torch.float32),
        improvement_logits=torch.tensor([[2.0, -1.0, 0.5]], dtype=torch.float32),
        branch_move_logits=torch.tensor([[[2.0, 0.0, -1.0], [0.5, 1.5, -2.0]]], dtype=torch.float32),
        branch_reply_logits=torch.tensor([[[0.0, 2.0, -1.0], [1.0, 0.5, -2.0]]], dtype=torch.float32),
        branch_hazard_logits=torch.tensor([[0.2, -0.3]], dtype=torch.float32),
        branch_wdl_logits=torch.tensor([[[0.2, -0.1, 0.0], [0.0, 0.1, -0.2]]], dtype=torch.float32),
        branch_uncertainty=torch.tensor([[0.4, 0.7]], dtype=torch.float32),
        wdl_logits=torch.tensor([[0.2, -0.1, 0.0]], dtype=torch.float32),
        mate_distance_logits=torch.tensor([[0.4, -0.1, 0.0, 0.2, -0.3, 0.1]], dtype=torch.float32),
        conversion_logits=torch.tensor([[0.2, 0.1, -0.4, 0.0]], dtype=torch.float32),
        move_quality_logits=torch.tensor([[0.1, 0.9]], dtype=torch.float32),
        collapse_logits=torch.tensor([[0.6, -0.6]], dtype=torch.float32),
        uncertainty=torch.tensor([0.25], dtype=torch.float32),
        halting_logits=torch.tensor([0.1], dtype=torch.float32),
    )
    batch = SimpleNamespace(
        board=SimpleNamespace(legal_move_mask=torch.tensor([[True, True, True]])),
        search_sensitivity_mask=torch.tensor([[True, False, True]]),
        policy_targets=torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32),
        step_policy_targets=torch.tensor([[[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]], dtype=torch.float32),
        rank_stability_targets=torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32),
        improvement_targets=torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32),
        branch_move_targets=torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=torch.float32),
        branch_reply_targets=torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float32),
        branch_reply_legal_masks=torch.tensor([[[True, True, False], [True, True, False]]]),
        branch_hazard_targets=torch.tensor([[0.1, 0.6]], dtype=torch.float32),
        branch_wdl_targets=torch.tensor([[[0.7, 0.2, 0.1], [0.2, 0.5, 0.3]]], dtype=torch.float32),
        branch_uncertainty_targets=torch.tensor([[0.90, 0.93]], dtype=torch.float32),
        wdl_targets=torch.tensor([[0.7, 0.2, 0.1]], dtype=torch.float32),
        mate_distance_targets=torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
        conversion_targets=torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
        move_quality_targets=torch.tensor([[0.0, 1.0]], dtype=torch.float32),
        collapse_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        uncertainty_targets=torch.tensor([0.5], dtype=torch.float32),
        halting_targets=torch.tensor([1.0], dtype=torch.float32),
    )

    _, metrics = search_trace_total_loss(outputs, batch)

    assert "branch_uncertainty_loss" in metrics
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/training/test_branch_uncertainty_loss.py tests/integration/test_trace_distill.py -v`

Expected: FAIL because `search_trace_total_loss()` does not yet supervise branch uncertainty.

- [ ] **Step 3: Add the uncertainty regression loss and integration assertions**

```python
def search_trace_total_loss(outputs, batch):
    # existing losses...
    branch_uncertainty = F.mse_loss(outputs.branch_uncertainty, batch.branch_uncertainty_targets)
    loss = (
        policy
        + step_policy
        + rank_stability
        + improvement
        + branch_moves
        + branch_reply
        + branch_hazard
        + branch_wdl
        + branch_uncertainty
        + wdl
        + mate_distance
        + conversion
        + move_quality
        + collapse
        + uncertainty
        + halting
    )
```

- [ ] **Step 4: Run the final verification commands**

Run: `conda run -n chess python -m pytest tests/unit/data/test_branch_uncertainty_targets.py tests/unit/model/test_branch_uncertainty_head.py tests/unit/training/test_branch_uncertainty_loss.py tests/integration/test_trace_distill.py -v && conda run -n chess python -m pytest tests/ -q && conda run -n chess python scripts/run_trace_distill.py`

Expected: PASS, the full suite remains green, and the trace-distillation script prints `branch_uncertainty_loss`.
