# Extended Value Heads Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the neural chess engine with additional categorical value heads for mate distance and conversion difficulty, and train them through both the synthetic smoke path and the file-backed search-trace distillation path.

**Architecture:** Keep the current WDL / move-quality / collapse stack and add two more categorical value channels: `mate_distance_logits` and `conversion_logits`. The synthetic fixtures and file-backed trace schema will each provide matching targets, `PlannerOutputs` / `RecurrentOutputs` will expose the extra logits, and both `total_loss` and `search_trace_total_loss` will supervise them with cross-entropy so the current smoke loops automatically start training the richer value system.

**Tech Stack:** Python 3.12 in conda environment `chess`, PyTorch 2.x with CUDA, `python-chess`, `pytest`

**Command Convention:** Every Python command in this plan must run inside the `chess` environment. Prefer `conda run -n chess ...` so the environment requirement stays explicit and reproducible.

---

### Task 1: Add Mate-Distance And Conversion Targets To Synthetic And Trace Data

**Files:**
- Modify: `tests/fixtures/search_traces/sample_trace.jsonl`
- Modify: `src/neuralchessengine/data/search_trace.py`
- Modify: `src/neuralchessengine/data/search_trace_batch.py`
- Modify: `src/neuralchessengine/data/schema.py`
- Modify: `src/neuralchessengine/data/batch.py`
- Modify: `src/neuralchessengine/data/synthetic.py`
- Test: `tests/unit/data/test_value_targets.py`
- Modify: `tests/unit/data/test_batch.py`
- Modify: `tests/unit/data/test_search_trace_loader.py`

- [ ] **Step 1: Write the failing data-target tests**

```python
from pathlib import Path

from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.data.search_trace_batch import build_search_trace_batch
from neuralchessengine.data.synthetic import build_synthetic_trace_batch


def test_search_trace_batch_includes_mate_distance_and_conversion_targets() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))

    batch = build_search_trace_batch(records, num_recurrent_steps=3)

    assert batch.mate_distance_targets.shape == (2, 6)
    assert batch.conversion_targets.shape == (2, 4)


def test_synthetic_trace_batch_includes_extended_value_targets() -> None:
    batch = build_synthetic_trace_batch(batch_size=2)

    assert batch.mate_distance_targets.shape == (2, 6)
    assert batch.conversion_targets.shape == (2, 4)
```

- [ ] **Step 2: Run the data tests to verify they fail**

Run: `conda run -n chess python -m pytest tests/unit/data/test_value_targets.py tests/unit/data/test_batch.py tests/unit/data/test_search_trace_loader.py -v`

Expected: FAIL because the schemas and fixtures do not yet expose `mate_distance_targets` or `conversion_targets`.

- [ ] **Step 3: Extend the trace and synthetic schemas**

```json
{"fen":"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1","snapshots":[...],"branches":[...],"wdl":[0.33,0.34,0.33],"mate_distance":[0,0,0,1,0,0],"conversion":[0,1,0,0],"move_quality":[0,0,0,0,1,0,0,0],"collapse":[0,1,0,0]}
{"fen":"6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1","snapshots":[...],"branches":[...],"wdl":[0.10,0.80,0.10],"mate_distance":[0,0,1,0,0,0],"conversion":[1,0,0,0],"move_quality":[0,0,1,0,0,0,0,0],"collapse":[1,0,0,0]}
```

```python
@dataclass(frozen=True)
class SearchTraceRecord:
    fen: str
    snapshots: tuple[SearchSnapshot, ...]
    branches: tuple[SearchBranch, ...]
    wdl: tuple[float, float, float]
    mate_distance: tuple[float, ...]
    conversion: tuple[float, ...]
    move_quality: tuple[float, ...]
    collapse: tuple[float, ...]
```

```python
@dataclass(frozen=True)
class TraceBatch:
    board: BoardBatch
    policy_targets: torch.Tensor
    wdl_targets: torch.Tensor
    mate_distance_targets: torch.Tensor
    conversion_targets: torch.Tensor
    move_quality_targets: torch.Tensor
    collapse_targets: torch.Tensor
    uncertainty_targets: torch.Tensor
    halting_targets: torch.Tensor
```

```python
return TraceBatch(
    board=board,
    policy_targets=policy_targets,
    wdl_targets=wdl_targets,
    mate_distance_targets=mate_distance_targets,
    conversion_targets=conversion_targets,
    move_quality_targets=move_quality_targets,
    collapse_targets=collapse_targets,
    uncertainty_targets=uncertainty_targets,
    halting_targets=halting_targets,
)
```

- [ ] **Step 4: Run the data tests to verify they pass**

Run: `conda run -n chess python -m pytest tests/unit/data/test_value_targets.py tests/unit/data/test_batch.py tests/unit/data/test_search_trace_loader.py -v`

Expected: PASS.

### Task 2: Add Mate-Distance And Conversion Heads To The Planner

**Files:**
- Modify: `src/neuralchessengine/config.py`
- Modify: `src/neuralchessengine/model/heads.py`
- Modify: `src/neuralchessengine/model/recurrent.py`
- Test: `tests/unit/model/test_value_heads.py`

- [ ] **Step 1: Write the failing model-head test**

```python
from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.model.recurrent import RecurrentPlanner


def test_recurrent_planner_emits_extended_value_logits() -> None:
    board = build_synthetic_trace_batch(batch_size=2).board
    model = RecurrentPlanner(ModelConfig(num_recurrent_steps=3))

    outputs = model(board)

    assert outputs.mate_distance_logits.shape == (2, 6)
    assert outputs.conversion_logits.shape == (2, 4)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/model/test_value_heads.py -v`

Expected: FAIL because the planner does not yet expose `mate_distance_logits` or `conversion_logits`.

- [ ] **Step 3: Add the new value-head config and planner outputs**

```python
@dataclass(frozen=True)
class ModelConfig:
    move_vocab_size: int = len(MOVE_VOCAB)
    seq_len: int = 65
    global_feature_dim: int = 8
    d_model: int = 256
    num_heads: int = 8
    num_layers: int = 4
    ffn_dim: int = 1024
    dropout: float = 0.0
    num_recurrent_steps: int = 4
    move_quality_bins: int = 8
    collapse_bins: int = 4
    mate_distance_bins: int = 6
    conversion_bins: int = 4
    num_branches: int = 2
```

```python
@dataclass(frozen=True)
class PlannerOutputs:
    policy_logits: torch.Tensor
    rank_stability_logits: torch.Tensor
    improvement_logits: torch.Tensor
    branch_move_logits: torch.Tensor
    branch_hazard_logits: torch.Tensor
    wdl_logits: torch.Tensor
    mate_distance_logits: torch.Tensor
    conversion_logits: torch.Tensor
    move_quality_logits: torch.Tensor
    collapse_logits: torch.Tensor
    uncertainty: torch.Tensor
    halting_logits: torch.Tensor
```

```python
class OutputHeads(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.num_branches = config.num_branches
        self.policy_head = nn.Linear(config.d_model, config.move_vocab_size)
        self.rank_stability_head = nn.Linear(config.d_model, config.move_vocab_size)
        self.improvement_head = nn.Linear(config.d_model, config.move_vocab_size)
        self.branch_move_head = nn.Linear(config.d_model, config.num_branches * config.move_vocab_size)
        self.branch_hazard_head = nn.Linear(config.d_model, config.num_branches)
        self.wdl_head = nn.Linear(config.d_model, 3)
        self.mate_distance_head = nn.Linear(config.d_model, config.mate_distance_bins)
        self.conversion_head = nn.Linear(config.d_model, config.conversion_bins)
        self.move_quality_head = nn.Linear(config.d_model, config.move_quality_bins)
        self.collapse_head = nn.Linear(config.d_model, config.collapse_bins)
```

- [ ] **Step 4: Run the model-head test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/model/test_value_heads.py -v`

Expected: PASS.

### Task 3: Train The Extended Value Heads In Both Loss Paths

**Files:**
- Modify: `src/neuralchessengine/training/losses.py`
- Modify: `src/neuralchessengine/training/search_trace.py`
- Modify: `tests/unit/training/test_train_step.py`
- Test: `tests/unit/training/test_value_losses.py`
- Modify: `tests/integration/test_trace_distill.py`

- [ ] **Step 1: Write the failing loss test**

```python
from types import SimpleNamespace

import torch

from neuralchessengine.training.losses import total_loss
from neuralchessengine.training.search_trace import search_trace_total_loss


def test_total_loss_and_search_trace_loss_report_extended_value_components() -> None:
    outputs = SimpleNamespace(
        policy_logits=torch.tensor([[2.0, 0.0, float("-inf")]], dtype=torch.float32),
        wdl_logits=torch.tensor([[0.3, -0.2, 0.1]], dtype=torch.float32),
        mate_distance_logits=torch.tensor([[0.4, -0.1, 0.0, 0.2, -0.3, 0.1]], dtype=torch.float32),
        conversion_logits=torch.tensor([[0.2, 0.1, -0.4, 0.0]], dtype=torch.float32),
        move_quality_logits=torch.tensor([[0.1, 0.2]], dtype=torch.float32),
        collapse_logits=torch.tensor([[0.5, -0.4]], dtype=torch.float32),
        uncertainty=torch.tensor([0.25], dtype=torch.float32),
        halting_logits=torch.tensor([0.15], dtype=torch.float32),
    )
    batch = SimpleNamespace(
        policy_targets=torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32),
        wdl_targets=torch.tensor([[0.7, 0.2, 0.1]], dtype=torch.float32),
        mate_distance_targets=torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
        conversion_targets=torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
        move_quality_targets=torch.tensor([[0.0, 1.0]], dtype=torch.float32),
        collapse_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        uncertainty_targets=torch.tensor([0.5], dtype=torch.float32),
        halting_targets=torch.tensor([1.0], dtype=torch.float32),
    )

    _, train_metrics = total_loss(outputs, batch)
    _, trace_metrics = search_trace_total_loss(
        SimpleNamespace(
            **outputs.__dict__,
            rank_stability_logits=torch.tensor([[1.0, -1.0, 0.5]], dtype=torch.float32),
            improvement_logits=torch.tensor([[1.0, -1.0, 0.5]], dtype=torch.float32),
            branch_move_logits=torch.tensor([[[2.0, 0.0, -1.0], [0.5, 1.5, -2.0]]], dtype=torch.float32),
            branch_hazard_logits=torch.tensor([[0.2, -0.3]], dtype=torch.float32),
            step_policy_logits=torch.tensor([[[1.0, 0.0, float("-inf")]], [[2.0, 0.0, float("-inf")]]], dtype=torch.float32),
        ),
        SimpleNamespace(
            **batch.__dict__,
            board=SimpleNamespace(legal_move_mask=torch.tensor([[True, True, True]])),
            search_sensitivity_mask=torch.tensor([[True, False, True]]),
            rank_stability_targets=torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32),
            improvement_targets=torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32),
            branch_move_targets=torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=torch.float32),
            branch_hazard_targets=torch.tensor([[0.1, 0.6]], dtype=torch.float32),
            step_policy_targets=torch.tensor([[[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]], dtype=torch.float32),
        ),
    )

    assert "mate_distance_loss" in train_metrics
    assert "conversion_loss" in train_metrics
    assert "mate_distance_loss" in trace_metrics
    assert "conversion_loss" in trace_metrics
```

- [ ] **Step 2: Run the loss test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/training/test_value_losses.py tests/unit/training/test_train_step.py tests/integration/test_trace_distill.py -v`

Expected: FAIL because the losses do not yet include the new value heads.

- [ ] **Step 3: Add the new losses and integration assertions**

```python
def total_loss(outputs, batch):
    policy = soft_cross_entropy(outputs.policy_logits, batch.policy_targets)
    wdl = soft_cross_entropy(outputs.wdl_logits, batch.wdl_targets)
    mate_distance = soft_cross_entropy(outputs.mate_distance_logits, batch.mate_distance_targets)
    conversion = soft_cross_entropy(outputs.conversion_logits, batch.conversion_targets)
    move_quality = soft_cross_entropy(outputs.move_quality_logits, batch.move_quality_targets)
    collapse = soft_cross_entropy(outputs.collapse_logits, batch.collapse_targets)
    uncertainty = F.mse_loss(outputs.uncertainty, batch.uncertainty_targets)
    halting = F.binary_cross_entropy_with_logits(outputs.halting_logits, batch.halting_targets)
    loss = policy + wdl + mate_distance + conversion + move_quality + collapse + uncertainty + halting
    return loss, {
        "loss": loss.detach(),
        "policy_loss": policy.detach(),
        "wdl_loss": wdl.detach(),
        "mate_distance_loss": mate_distance.detach(),
        "conversion_loss": conversion.detach(),
        "move_quality_loss": move_quality.detach(),
        "collapse_loss": collapse.detach(),
        "uncertainty_loss": uncertainty.detach(),
        "halting_loss": halting.detach(),
    }
```

```python
def search_trace_total_loss(outputs, batch):
    # existing losses...
    mate_distance = soft_cross_entropy(outputs.mate_distance_logits, batch.mate_distance_targets)
    conversion = soft_cross_entropy(outputs.conversion_logits, batch.conversion_targets)
    loss = (
        policy
        + step_policy
        + rank_stability
        + improvement
        + branch_moves
        + branch_hazard
        + wdl
        + mate_distance
        + conversion
        + move_quality
        + collapse
        + uncertainty
        + halting
    )
    return loss, {
        # existing metrics...
        "mate_distance_loss": mate_distance.detach(),
        "conversion_loss": conversion.detach(),
    }
```

```python
def test_trace_distillation_runs_one_step_on_fixture() -> None:
    from neuralchessengine.training.distill_step import run_trace_distill

    metrics = run_trace_distill(num_steps=1)

    for key in (
        "loss",
        "step_policy_loss",
        "rank_stability_loss",
        "improvement_loss",
        "branch_move_loss",
        "branch_hazard_loss",
        "mate_distance_loss",
        "conversion_loss",
    ):
        assert math.isfinite(metrics[key])
        assert metrics[key] > 0.0
```

- [ ] **Step 4: Run the final verification commands**

Run: `conda run -n chess python -m pytest tests/unit/data/test_value_targets.py tests/unit/model/test_value_heads.py tests/unit/training/test_value_losses.py tests/integration/test_trace_distill.py -v && conda run -n chess python -m pytest tests/ -v && conda run -n chess python scripts/run_trace_distill.py`

Expected: PASS, the full suite remains green, and the trace distillation script prints `mate_distance_loss` and `conversion_loss`.
