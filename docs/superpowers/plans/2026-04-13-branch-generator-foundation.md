# Branch Generator Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the first structured branch-generator path so the planner can predict a small set of candidate branches from search traces instead of only flat move-level signals.

**Architecture:** Extend the file-backed search traces with compact branch objects, collate those objects into dense top-K branch targets, expose branch move and hazard logits from the planner, and train them through the existing trace-distillation loop. This slice stops at root-move branch identities plus branch hazard supervision; reply-family, latent continuation codes, and micro-planner feedback stay out of scope.

**Tech Stack:** Python 3.12 in conda environment `chess`, PyTorch 2.x with CUDA, `python-chess`, `pytest`

**Command Convention:** Every Python command in this plan must run inside the `chess` environment. Prefer `conda run -n chess ...` so the environment requirement stays explicit and reproducible.

---

### Task 1: Add Compact Branch Objects To The Search-Trace Schema

**Files:**
- Modify: `tests/fixtures/search_traces/sample_trace.jsonl`
- Modify: `src/neuralchessengine/data/search_trace.py`
- Test: `tests/unit/data/test_search_trace_loader.py`

- [ ] **Step 1: Write the failing branch-loader assertion**

```python
def test_load_search_trace_records_parses_multi_budget_jsonl_fixture() -> None:
    fixture_path = Path("tests/fixtures/search_traces/sample_trace.jsonl")

    records = load_search_trace_records(fixture_path)

    assert len(records[0].branches) == 2
    assert records[0].branches[0].move == "c7c5"
    assert records[0].branches[0].hazard == 0.10
    assert records[1].branches[1].move == "g2g4"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/data/test_search_trace_loader.py -v`

Expected: FAIL because `SearchTraceRecord` does not yet expose parsed branch objects.

- [ ] **Step 3: Extend the fixture and loader**

```json
{"fen":"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1","snapshots":[{"budget":1,"ranked_moves":["e7e5","c7c5","g8f6"]},{"budget":2,"ranked_moves":["c7c5","e7e5","g8f6"]},{"budget":4,"ranked_moves":["c7c5","e7e5","g8f6"]}],"branches":[{"move":"c7c5","hazard":0.10},{"move":"e7e5","hazard":0.35}],"wdl":[0.33,0.34,0.33],"move_quality":[0,0,0,0,1,0,0,0],"collapse":[0,1,0,0]}
{"fen":"6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1","snapshots":[{"budget":1,"ranked_moves":["g2g4","g2g3","f2f3"]},{"budget":2,"ranked_moves":["g2g3","g2g4","f2f3"]},{"budget":4,"ranked_moves":["g2g3","f2f3","g2g4"]}],"branches":[{"move":"g2g3","hazard":0.05},{"move":"g2g4","hazard":0.55}],"wdl":[0.10,0.80,0.10],"move_quality":[0,0,1,0,0,0,0,0],"collapse":[1,0,0,0]}
```

```python
@dataclass(frozen=True)
class SearchBranch:
    move: str
    hazard: float


@dataclass(frozen=True)
class SearchTraceRecord:
    fen: str
    snapshots: tuple[SearchSnapshot, ...]
    branches: tuple[SearchBranch, ...]
    wdl: tuple[float, float, float]
    move_quality: tuple[float, ...]
    collapse: tuple[float, ...]
```

```python
branches=tuple(
    SearchBranch(
        move=branch["move"],
        hazard=float(branch["hazard"]),
    )
    for branch in payload["branches"]
),
```

- [ ] **Step 4: Run the loader test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/data/test_search_trace_loader.py -v`

Expected: PASS.

### Task 2: Collate Branch Targets And Emit Branch Logits From The Planner

**Files:**
- Modify: `src/neuralchessengine/config.py`
- Modify: `src/neuralchessengine/data/search_trace_batch.py`
- Modify: `src/neuralchessengine/model/heads.py`
- Modify: `src/neuralchessengine/model/recurrent.py`
- Test: `tests/unit/data/test_branch_targets.py`
- Test: `tests/unit/model/test_branch_generator.py`

- [ ] **Step 1: Write the failing branch-target and branch-shape tests**

```python
import pytest

from pathlib import Path

from neuralchessengine.board.move_vocab import move_to_index
from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.data.search_trace_batch import build_search_trace_batch


def test_search_trace_batch_builds_branch_targets() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))

    batch = build_search_trace_batch(records, num_recurrent_steps=3)

    assert batch.branch_move_targets.shape[:2] == (2, 2)
    assert batch.branch_hazard_targets.shape == (2, 2)
    assert int(batch.branch_move_targets[0, 0].argmax().item()) == move_to_index("c7c5")
    assert int(batch.branch_move_targets[1, 1].argmax().item()) == move_to_index("g2g4")
    assert float(batch.branch_hazard_targets[1, 1]) == pytest.approx(0.55)
```

```python
import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.model.recurrent import RecurrentPlanner


def test_recurrent_planner_emits_branch_logits() -> None:
    board = build_synthetic_trace_batch(batch_size=2).board
    model = RecurrentPlanner(ModelConfig(num_recurrent_steps=3, num_branches=2))

    outputs = model(board)

    assert outputs.branch_move_logits.shape == (2, 2, board.legal_move_mask.shape[1])
    assert outputs.branch_hazard_logits.shape == (2, 2)


def test_branch_move_logits_are_finite_only_on_legal_moves() -> None:
    board = build_synthetic_trace_batch(batch_size=2).board
    model = RecurrentPlanner(ModelConfig(num_recurrent_steps=3, num_branches=2))

    outputs = model(board)

    expanded_legal = board.legal_move_mask.unsqueeze(1).expand(-1, outputs.branch_move_logits.shape[1], -1)
    assert torch.isfinite(outputs.branch_move_logits[expanded_legal]).all()
    assert torch.isneginf(outputs.branch_move_logits[~expanded_legal]).all()
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `conda run -n chess python -m pytest tests/unit/data/test_branch_targets.py tests/unit/model/test_branch_generator.py -v`

Expected: FAIL because branch targets and branch logits do not yet exist.

- [ ] **Step 3: Add branch-target collation and branch heads**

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
    num_branches: int = 2
```

```python
@dataclass(frozen=True)
class SearchTraceBatch:
    # existing fields...
    branch_move_targets: torch.Tensor
    branch_hazard_targets: torch.Tensor
```

```python
def _branch_targets(records: list[SearchTraceRecord], num_branches: int):
    move_targets = []
    hazard_targets = []
    for record in records:
        if len(record.branches) < num_branches:
            raise ValueError("every search trace record must provide enough branch targets")
        legal_moves = {move.uci() for move in chess.Board(record.fen).legal_moves}
        selected_branches = record.branches[:num_branches]
        for branch in selected_branches:
            if branch.move not in legal_moves:
                raise ValueError(f"branch move {branch.move} is illegal for trace position {record.fen}")
        move_indices = [move_to_index(branch.move) for branch in selected_branches]
        move_targets.append(F.one_hot(torch.tensor(move_indices), num_classes=len(MOVE_VOCAB)).to(torch.float32))
        hazard_targets.append(torch.tensor([branch.hazard for branch in selected_branches], dtype=torch.float32))
    return torch.stack(move_targets, dim=0), torch.stack(hazard_targets, dim=0)
```

```python
class PlannerOutputs:
    # existing fields...
    branch_move_logits: torch.Tensor
    branch_hazard_logits: torch.Tensor
```

```python
class OutputHeads(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.policy_head = nn.Linear(config.d_model, config.move_vocab_size)
        self.branch_move_head = nn.Linear(config.d_model, config.num_branches * config.move_vocab_size)
        self.branch_hazard_head = nn.Linear(config.d_model, config.num_branches)
        # existing heads...

    def forward(self, pooled, legal_move_mask) -> PlannerOutputs:
        # existing validation...
        branch_move_logits = self.branch_move_head(pooled).view(pooled.shape[0], -1, legal_move_mask.shape[1])
        return PlannerOutputs(
            # existing outputs...
            branch_move_logits=branch_move_logits,
            branch_hazard_logits=self.branch_hazard_head(pooled),
        )
```

- [ ] **Step 4: Run the branch-target and branch-shape tests to verify they pass**

Run: `conda run -n chess python -m pytest tests/unit/data/test_branch_targets.py tests/unit/model/test_branch_generator.py -v`

Expected: PASS.

### Task 3: Train Branch Move And Hazard Predictions In The Distillation Loop

**Files:**
- Modify: `src/neuralchessengine/training/search_trace.py`
- Modify: `tests/integration/test_trace_distill.py`
- Test: `tests/unit/training/test_branch_losses.py`

- [ ] **Step 1: Write the failing branch-loss test**

```python
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from neuralchessengine.training.search_trace import branch_move_loss, search_trace_total_loss


def test_search_trace_total_loss_reports_branch_components() -> None:
    branch_logits = torch.tensor(
        [[[2.0, 0.0, -1.0], [0.5, 1.5, -2.0]]],
        dtype=torch.float32,
    )
    branch_targets = torch.tensor(
        [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
        dtype=torch.float32,
    )
    hazard_logits = torch.tensor([[0.2, -0.3]], dtype=torch.float32)
    hazard_targets = torch.tensor([[0.1, 0.6]], dtype=torch.float32)

    branch_loss = branch_move_loss(branch_logits, branch_targets)
    expected_hazard = F.mse_loss(hazard_logits, hazard_targets)

    outputs = SimpleNamespace(
        policy_logits=torch.tensor([[2.0, 0.0, float("-inf")]], dtype=torch.float32),
        step_policy_logits=torch.tensor([[[1.0, 0.0, float("-inf")]], [[2.0, 0.0, float("-inf")]]], dtype=torch.float32),
        rank_stability_logits=torch.tensor([[2.0, -1.0, 0.5]], dtype=torch.float32),
        improvement_logits=torch.tensor([[2.0, -1.0, 0.5]], dtype=torch.float32),
        branch_move_logits=branch_logits,
        branch_hazard_logits=hazard_logits,
        wdl_logits=torch.tensor([[0.2, -0.1, 0.0]], dtype=torch.float32),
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
        branch_move_targets=branch_targets,
        branch_hazard_targets=hazard_targets,
        wdl_targets=torch.tensor([[0.7, 0.2, 0.1]], dtype=torch.float32),
        move_quality_targets=torch.tensor([[0.0, 1.0]], dtype=torch.float32),
        collapse_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        uncertainty_targets=torch.tensor([0.5], dtype=torch.float32),
        halting_targets=torch.tensor([1.0], dtype=torch.float32),
    )

    loss, metrics = search_trace_total_loss(outputs, batch)

    assert torch.isfinite(branch_loss)
    assert torch.isfinite(loss)
    assert torch.allclose(metrics["branch_move_loss"], branch_loss.detach())
    assert torch.allclose(metrics["branch_hazard_loss"], expected_hazard.detach())
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/training/test_branch_losses.py -v`

Expected: FAIL because branch losses do not yet exist.

- [ ] **Step 3: Add branch losses and propagate them into the smoke loop**

```python
def branch_move_loss(branch_move_logits: torch.Tensor, branch_move_targets: torch.Tensor) -> torch.Tensor:
    losses = [
        soft_cross_entropy(branch_move_logits[:, branch_idx, :], branch_move_targets[:, branch_idx, :])
        for branch_idx in range(branch_move_logits.shape[1])
    ]
    return torch.stack(losses).mean()


def search_trace_total_loss(outputs, batch):
    # existing losses...
    branch_moves = branch_move_loss(outputs.branch_move_logits, batch.branch_move_targets)
    branch_hazard = F.mse_loss(outputs.branch_hazard_logits, batch.branch_hazard_targets)
    loss = (
        policy
        + step_policy
        + rank_stability
        + improvement
        + branch_moves
        + branch_hazard
        + wdl
        + move_quality
        + collapse
        + uncertainty
        + halting
    )
    return loss, {
        # existing metrics...
        "branch_move_loss": branch_moves.detach(),
        "branch_hazard_loss": branch_hazard.detach(),
    }
```

```python
import math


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
    ):
        assert math.isfinite(metrics[key])
        assert metrics[key] > 0.0
```

- [ ] **Step 4: Run the final verification commands**

Run: `conda run -n chess python -m pytest tests/unit/data/test_branch_targets.py tests/unit/model/test_branch_generator.py tests/unit/training/test_branch_losses.py tests/integration/test_trace_distill.py -v && conda run -n chess python -m pytest tests/ -v && conda run -n chess python scripts/run_trace_distill.py`

Expected: PASS, the full suite remains green, and the script prints a metrics dictionary containing `branch_move_loss` and `branch_hazard_loss`.
