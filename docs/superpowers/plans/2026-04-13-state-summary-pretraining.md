# State Summary Pretraining Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the current Stage 1 pretraining path with material-summary and king-safety summary prediction heads.

**Architecture:** Reuse the existing `PretrainBatch`, `RepresentationPretrainer`, and `pretrain_loss()` flow. Add categorical material-count and king-zone pressure targets to the batch, pooled board-summary heads to the pretrainer, and categorical cross-entropy losses plus smoke metrics on top of the current masked-square, legal-move, and attack-map objectives.

**Tech Stack:** Python 3.12 in conda environment `chess`, PyTorch 2.x with CUDA, `python-chess`, `pytest`

---

### Task 1: Add Material And King-Safety Targets To Pretraining Batches

**Files:**
- Modify: `src/neuralchessengine/pretrain/schema.py`
- Modify: `src/neuralchessengine/pretrain/data.py`
- Test: `tests/unit/pretrain/test_summary_targets.py`

- [ ] **Step 1: Write the failing summary-target tests**

```python
import pytest

from neuralchessengine.pretrain.data import build_pretrain_batch


def test_build_pretrain_batch_derives_material_summary_targets() -> None:
    fens = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
    ]

    batch = build_pretrain_batch(fens, mask_probability=0.5, seed=7)

    assert batch.material_summary_targets.tolist() == [
        [8, 2, 2, 2, 1, 8, 2, 2, 2, 1],
        [3, 0, 0, 0, 0, 3, 0, 0, 0, 0],
    ]


def test_build_pretrain_batch_derives_king_safety_buckets() -> None:
    fens = ["6k1/8/8/8/7q/8/8/6K1 w - - 0 1"]

    batch = build_pretrain_batch(fens, mask_probability=0.5, seed=7)

    assert batch.king_safety_targets.tolist() == [[2, 0]]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_summary_targets.py -v`

Expected: FAIL because `PretrainBatch` and `build_pretrain_batch()` do not yet expose summary targets.

- [ ] **Step 3: Add summary target derivation**

```python
@dataclass(frozen=True)
class PretrainBatch:
    board: BoardBatch
    original_square_tokens: torch.Tensor
    masked_square_targets: torch.Tensor
    masked_square_mask: torch.Tensor
    legal_move_targets: torch.Tensor
    attack_map_targets: torch.Tensor
    material_summary_targets: torch.Tensor
    king_safety_targets: torch.Tensor
```

```python
_MATERIAL_ORDER = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
)


def _material_summary_targets(boards: list[chess.Board]) -> torch.Tensor:
    rows = []
    for board in boards:
        row = []
        for color in (chess.WHITE, chess.BLACK):
            for piece_type in _MATERIAL_ORDER:
                row.append(min(len(board.pieces(piece_type, color)), 8))
        rows.append(row)
    return torch.tensor(rows, dtype=torch.long)


def _king_zone(square: chess.Square) -> set[chess.Square]:
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)
    zone = set()
    for file_delta in (-1, 0, 1):
        for rank_delta in (-1, 0, 1):
            next_file = file_idx + file_delta
            next_rank = rank_idx + rank_delta
            if 0 <= next_file < 8 and 0 <= next_rank < 8:
                zone.add(chess.square(next_file, next_rank))
    return zone


def _king_safety_targets(boards: list[chess.Board]) -> torch.Tensor:
    rows = []
    for board in boards:
        row = []
        for color in (chess.WHITE, chess.BLACK):
            king_square = board.king(color)
            enemy = not color
            attacked = sum(int(board.is_attacked_by(enemy, square)) for square in _king_zone(king_square))
            row.append(min(attacked, 4))
        rows.append(row)
    return torch.tensor(rows, dtype=torch.long)
```

- [ ] **Step 4: Run the summary-target tests to verify they pass**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_summary_targets.py -v`

Expected: PASS.

### Task 2: Add Summary Heads To The Existing Pretrainer

**Files:**
- Modify: `src/neuralchessengine/pretrain/model.py`
- Test: `tests/unit/pretrain/test_summary_model.py`

- [ ] **Step 1: Write the failing summary-head test**

```python
from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.data import build_pretrain_batch
from neuralchessengine.pretrain.model import RepresentationPretrainer


def test_representation_pretrainer_emits_summary_logits() -> None:
    fens = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
    ]
    batch = build_pretrain_batch(fens, mask_probability=0.5, seed=7)
    model = RepresentationPretrainer(ModelConfig())

    outputs = model(batch.board)

    assert outputs.material_summary_logits.shape == (2, 10, 9)
    assert outputs.king_safety_logits.shape == (2, 2, 5)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_summary_model.py -v`

Expected: FAIL because the pretrainer does not yet emit summary logits.

- [ ] **Step 3: Add pooled summary heads**

```python
@dataclass(frozen=True)
class PretrainOutputs:
    masked_square_logits: torch.Tensor
    legal_move_logits: torch.Tensor
    attack_map_logits: torch.Tensor
    material_summary_logits: torch.Tensor
    king_safety_logits: torch.Tensor
```

```python
class RepresentationPretrainer(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.embedder = SquareTokenEmbedder(config)
        self.trunk = TransformerTrunk(config)
        self.masked_square_head = nn.Linear(config.d_model, 13)
        self.legal_move_head = nn.Linear(config.d_model, config.move_vocab_size)
        self.attack_map_head = nn.Linear(config.d_model, 2)
        self.material_summary_head = nn.Linear(config.d_model, 10 * 9)
        self.king_safety_head = nn.Linear(config.d_model, 2 * 5)

    def forward(self, board) -> PretrainOutputs:
        tokens = self.embedder(board)
        encoded = self.trunk(tokens)
        square_tokens = encoded[:, 1:]
        pooled = encoded[:, 0]
        return PretrainOutputs(
            masked_square_logits=self.masked_square_head(square_tokens),
            legal_move_logits=self.legal_move_head(pooled),
            attack_map_logits=self.attack_map_head(square_tokens),
            material_summary_logits=self.material_summary_head(pooled).view(pooled.shape[0], 10, 9),
            king_safety_logits=self.king_safety_head(pooled).view(pooled.shape[0], 2, 5),
        )
```

- [ ] **Step 4: Run the summary-head test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_summary_model.py -v`

Expected: PASS.

### Task 3: Train The Summary Heads In The Smoke Pretraining Loop

**Files:**
- Modify: `src/neuralchessengine/pretrain/losses.py`
- Modify: `tests/unit/pretrain/test_losses.py`
- Modify: `tests/integration/test_pretrain_smoke.py`
- Test: `tests/unit/pretrain/test_summary_losses.py`

- [ ] **Step 1: Write the failing summary-loss test**

```python
from types import SimpleNamespace

import torch

from neuralchessengine.pretrain.losses import pretrain_loss


def test_pretrain_loss_reports_summary_components() -> None:
    outputs = SimpleNamespace(
        masked_square_logits=torch.tensor([[[3.0] + [0.0] * 12]], dtype=torch.float32),
        legal_move_logits=torch.tensor([[0.2, -0.1]], dtype=torch.float32),
        attack_map_logits=torch.tensor([[[0.3, -0.2]]], dtype=torch.float32),
        material_summary_logits=torch.zeros(1, 10, 9, dtype=torch.float32),
        king_safety_logits=torch.zeros(1, 2, 5, dtype=torch.float32),
    )
    batch = SimpleNamespace(
        masked_square_targets=torch.tensor([[0]], dtype=torch.long),
        masked_square_mask=torch.tensor([[True]]),
        legal_move_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        attack_map_targets=torch.tensor([[[1.0, 0.0]]], dtype=torch.float32),
        material_summary_targets=torch.tensor([[8, 2, 2, 2, 1, 8, 2, 2, 2, 1]], dtype=torch.long),
        king_safety_targets=torch.tensor([[2, 0]], dtype=torch.long),
    )

    _, metrics = pretrain_loss(outputs, batch)

    assert "material_summary_loss" in metrics
    assert "king_safety_loss" in metrics
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_summary_losses.py tests/integration/test_pretrain_smoke.py -v`

Expected: FAIL because the pretraining loss does not yet include the summary heads.

- [ ] **Step 3: Add summary losses and smoke assertions**

```python
def pretrain_loss(outputs, batch):
    masked_logits = outputs.masked_square_logits[batch.masked_square_mask]
    masked_targets = batch.masked_square_targets[batch.masked_square_mask]
    masked_square = F.cross_entropy(masked_logits, masked_targets)
    legal_move = F.binary_cross_entropy_with_logits(outputs.legal_move_logits, batch.legal_move_targets)
    attack_map = F.binary_cross_entropy_with_logits(outputs.attack_map_logits, batch.attack_map_targets)
    material_summary = F.cross_entropy(
        outputs.material_summary_logits.view(-1, outputs.material_summary_logits.shape[-1]),
        batch.material_summary_targets.view(-1),
    )
    king_safety = F.cross_entropy(
        outputs.king_safety_logits.view(-1, outputs.king_safety_logits.shape[-1]),
        batch.king_safety_targets.view(-1),
    )
    loss = masked_square + legal_move + attack_map + material_summary + king_safety
    return loss, {
        "loss": loss.detach(),
        "masked_square_loss": masked_square.detach(),
        "legal_move_loss": legal_move.detach(),
        "attack_map_loss": attack_map.detach(),
        "material_summary_loss": material_summary.detach(),
        "king_safety_loss": king_safety.detach(),
    }
```

```python
def test_pretrain_smoke_training_runs_on_cuda_fixture() -> None:
    from neuralchessengine.training.pretrain import run_pretrain_smoke

    metrics = run_pretrain_smoke(num_steps=2, batch_size=2)

    for key in (
        "loss",
        "masked_square_loss",
        "legal_move_loss",
        "attack_map_loss",
        "material_summary_loss",
        "king_safety_loss",
    ):
        assert math.isfinite(metrics[key])
        assert metrics[key] > 0.0
```

- [ ] **Step 4: Run the final verification commands**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_summary_targets.py tests/unit/pretrain/test_summary_model.py tests/unit/pretrain/test_summary_losses.py tests/integration/test_pretrain_smoke.py -v && conda run -n chess python -m pytest tests/ -q && conda run -n chess python scripts/run_pretrain_smoke.py`

Expected: PASS, the full suite remains green, and the smoke script prints `material_summary_loss` and `king_safety_loss`.
