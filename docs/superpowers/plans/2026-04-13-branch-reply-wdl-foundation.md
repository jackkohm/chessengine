# Branch Reply And WDL Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the structured branch generator with branch-local reply supervision and branch-local WDL distributions.

**Architecture:** Keep the current root branch slots and enrich each slot with a modal reply move plus a branch-local WDL distribution. The trace loader will parse `reply_move` and branch `wdl`, the batch builder will derive branch reply one-hot targets plus child-position legal masks, the planner will emit `branch_reply_logits` and `branch_wdl_logits`, and `search_trace_total_loss()` will supervise both with masked cross-entropy.

**Tech Stack:** Python 3.12 in conda environment `chess`, PyTorch 2.x with CUDA, `python-chess`, `pytest`

---

### Task 1: Add Branch Reply And Branch WDL Targets To Search Traces

**Files:**
- Modify: `tests/fixtures/search_traces/sample_trace.jsonl`
- Modify: `src/neuralchessengine/data/search_trace.py`
- Modify: `src/neuralchessengine/data/search_trace_batch.py`
- Modify: `tests/unit/data/test_search_trace_loader.py`
- Test: `tests/unit/data/test_branch_reply_targets.py`

- [ ] **Step 1: Write the failing branch-reply target test**

```python
from pathlib import Path

from neuralchessengine.board.move_vocab import move_to_index
from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.data.search_trace_batch import build_search_trace_batch


def test_search_trace_batch_builds_branch_reply_and_wdl_targets() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))

    batch = build_search_trace_batch(records, num_recurrent_steps=3)

    assert batch.branch_reply_targets.shape[:2] == (2, 2)
    assert batch.branch_reply_legal_masks.shape == batch.branch_reply_targets.shape
    assert batch.branch_wdl_targets.shape == (2, 2, 3)
    assert int(batch.branch_reply_targets[0, 0].argmax().item()) == move_to_index("g1f3")
    assert batch.branch_wdl_targets[1, 1].tolist() == [0.05, 0.90, 0.05]
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/data/test_branch_reply_targets.py tests/unit/data/test_search_trace_loader.py -v`

Expected: FAIL because the branch schema and batch builder do not yet expose reply or branch-WDL targets.

- [ ] **Step 3: Extend the branch trace schema and target collation**

```json
{"move":"c7c5","reply_move":"g1f3","wdl":[0.36,0.33,0.31],"hazard":0.10}
{"move":"e7e5","reply_move":"g1f3","wdl":[0.39,0.32,0.29],"hazard":0.35}
```

```python
@dataclass(frozen=True)
class SearchBranch:
    move: str
    reply_move: str
    wdl: tuple[float, float, float]
    hazard: float
```

```python
branch_reply_targets = []
branch_reply_legal_masks = []
branch_wdl_targets = []
for record in records:
    board = chess.Board(record.fen)
    selected = record.branches[:num_branches]
    reply_target_rows = []
    reply_legal_rows = []
    reply_wdl_rows = []
    for branch in selected:
        child = board.copy(stack=False)
        child.push(chess.Move.from_uci(branch.move))
        reply_mask = torch.from_numpy(legal_move_mask(child))
        reply_idx = move_to_index(branch.reply_move)
        if not bool(reply_mask[reply_idx].item()):
            raise ValueError(f"branch reply move {branch.reply_move} is illegal after {branch.move} in {record.fen}")
        reply_target_rows.append(F.one_hot(torch.tensor(reply_idx), num_classes=len(MOVE_VOCAB)).to(torch.float32))
        reply_legal_rows.append(reply_mask)
        reply_wdl_rows.append(torch.tensor(branch.wdl, dtype=torch.float32))
    branch_reply_targets.append(torch.stack(reply_target_rows, dim=0))
    branch_reply_legal_masks.append(torch.stack(reply_legal_rows, dim=0))
    branch_wdl_targets.append(torch.stack(reply_wdl_rows, dim=0))
```

- [ ] **Step 4: Run the branch-reply data tests to verify they pass**

Run: `conda run -n chess python -m pytest tests/unit/data/test_branch_reply_targets.py tests/unit/data/test_search_trace_loader.py -v`

Expected: PASS.

### Task 2: Add Branch Reply And Branch WDL Planner Heads

**Files:**
- Modify: `src/neuralchessengine/model/heads.py`
- Modify: `src/neuralchessengine/model/recurrent.py`
- Test: `tests/unit/model/test_branch_reply_heads.py`

- [ ] **Step 1: Write the failing branch-head test**

```python
from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.model.recurrent import RecurrentPlanner


def test_recurrent_planner_emits_branch_reply_and_branch_wdl_logits() -> None:
    board = build_synthetic_trace_batch(batch_size=2).board
    model = RecurrentPlanner(ModelConfig(num_recurrent_steps=3, num_branches=2))

    outputs = model(board)

    assert outputs.branch_reply_logits.shape == (2, 2, board.legal_move_mask.shape[1])
    assert outputs.branch_wdl_logits.shape == (2, 2, 3)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/model/test_branch_reply_heads.py -v`

Expected: FAIL because the planner does not yet emit reply or branch-WDL logits.

- [ ] **Step 3: Add the new branch heads**

```python
@dataclass(frozen=True)
class PlannerOutputs:
    # existing fields...
    branch_reply_logits: torch.Tensor
    branch_wdl_logits: torch.Tensor
```

```python
class OutputHeads(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.num_branches = config.num_branches
        # existing heads...
        self.branch_reply_head = nn.Linear(config.d_model, config.num_branches * config.move_vocab_size)
        self.branch_wdl_head = nn.Linear(config.d_model, config.num_branches * 3)

    def forward(self, pooled, legal_move_mask) -> PlannerOutputs:
        raw_branch_reply = self.branch_reply_head(pooled).view(pooled.shape[0], self.num_branches, legal_move_mask.shape[1])
        branch_wdl = self.branch_wdl_head(pooled).view(pooled.shape[0], self.num_branches, 3)
        return PlannerOutputs(
            # existing outputs...
            branch_reply_logits=raw_branch_reply,
            branch_wdl_logits=branch_wdl,
        )
```

- [ ] **Step 4: Run the branch-head test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/model/test_branch_reply_heads.py -v`

Expected: PASS.

### Task 3: Train Branch Reply And Branch WDL In Trace Distillation

**Files:**
- Modify: `src/neuralchessengine/training/search_trace.py`
- Modify: `tests/unit/training/test_branch_losses.py`
- Modify: `tests/integration/test_trace_distill.py`
- Test: `tests/unit/training/test_branch_reply_losses.py`

- [ ] **Step 1: Write the failing branch-loss test**

```python
from types import SimpleNamespace

import torch

from neuralchessengine.training.search_trace import search_trace_total_loss


def test_search_trace_total_loss_reports_branch_reply_and_branch_wdl_components() -> None:
    outputs = SimpleNamespace(
        policy_logits=torch.tensor([[2.0, 0.0, float("-inf")]], dtype=torch.float32),
        step_policy_logits=torch.tensor([[[1.0, 0.0, float("-inf")]], [[2.0, 0.0, float("-inf")]]], dtype=torch.float32),
        rank_stability_logits=torch.tensor([[2.0, -1.0, 0.5]], dtype=torch.float32),
        improvement_logits=torch.tensor([[2.0, -1.0, 0.5]], dtype=torch.float32),
        branch_move_logits=torch.tensor([[[2.0, 0.0, -1.0], [0.5, 1.5, -2.0]]], dtype=torch.float32),
        branch_reply_logits=torch.tensor([[[0.0, 2.0, -1.0], [1.0, 0.5, -2.0]]], dtype=torch.float32),
        branch_reply_legal_masks=torch.tensor([[[True, True, False], [True, True, False]]]),
        branch_hazard_logits=torch.tensor([[0.2, -0.3]], dtype=torch.float32),
        branch_wdl_logits=torch.tensor([[[0.2, -0.1, 0.0], [0.0, 0.1, -0.2]]], dtype=torch.float32),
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
        wdl_targets=torch.tensor([[0.7, 0.2, 0.1]], dtype=torch.float32),
        mate_distance_targets=torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
        conversion_targets=torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
        move_quality_targets=torch.tensor([[0.0, 1.0]], dtype=torch.float32),
        collapse_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        uncertainty_targets=torch.tensor([0.5], dtype=torch.float32),
        halting_targets=torch.tensor([1.0], dtype=torch.float32),
    )

    _, metrics = search_trace_total_loss(outputs, batch)

    assert "branch_reply_loss" in metrics
    assert "branch_wdl_loss" in metrics
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/training/test_branch_reply_losses.py tests/integration/test_trace_distill.py -v`

Expected: FAIL because the distillation loss does not yet supervise branch reply or branch WDL.

- [ ] **Step 3: Add the new branch losses and integration assertions**

```python
def branch_reply_loss(
    branch_reply_logits: torch.Tensor,
    branch_reply_targets: torch.Tensor,
    branch_reply_legal_masks: torch.Tensor,
) -> torch.Tensor:
    losses = []
    for branch_idx in range(branch_reply_logits.shape[1]):
        masked_logits = branch_reply_logits[:, branch_idx, :].masked_fill(
            ~branch_reply_legal_masks[:, branch_idx, :],
            float("-inf"),
        )
        losses.append(soft_cross_entropy(masked_logits, branch_reply_targets[:, branch_idx, :]))
    return torch.stack(losses).mean()


def search_trace_total_loss(outputs, batch):
    # existing losses...
    branch_reply = branch_reply_loss(
        outputs.branch_reply_logits,
        batch.branch_reply_targets,
        batch.branch_reply_legal_masks,
    )
    branch_wdl = torch.stack(
        [
            soft_cross_entropy(outputs.branch_wdl_logits[:, branch_idx, :], batch.branch_wdl_targets[:, branch_idx, :])
            for branch_idx in range(outputs.branch_wdl_logits.shape[1])
        ]
    ).mean()
    loss = (
        policy
        + step_policy
        + rank_stability
        + improvement
        + branch_moves
        + branch_reply
        + branch_hazard
        + branch_wdl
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

Run: `conda run -n chess python -m pytest tests/unit/data/test_branch_reply_targets.py tests/unit/model/test_branch_reply_heads.py tests/unit/training/test_branch_reply_losses.py tests/integration/test_trace_distill.py -v && conda run -n chess python -m pytest tests/ -q && conda run -n chess python scripts/run_trace_distill.py`

Expected: PASS, the full suite remains green, and the trace-distillation script prints `branch_reply_loss` and `branch_wdl_loss`.
