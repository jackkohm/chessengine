# Representation Pretraining Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a Stage 1 pretraining foundation that teaches the shared transformer backbone masked square reconstruction, legal move prediction, and attack map prediction before further planning-oriented training.

**Architecture:** Create a dedicated `pretrain` package that reuses the current square-token embedder and transformer trunk, but adds pretraining-specific data builders, heads, losses, and a smoke-training loop. The input batch will replace a deterministic subset of occupied squares with a dedicated mask token, while targets supervise piece reconstruction on masked squares only plus pooled legal-move and per-square attack-map prediction.

**Tech Stack:** Python 3.12 in conda environment `chess`, PyTorch 2.x with CUDA, `python-chess`, `pytest`

---

### Task 1: Add Deterministic Pretraining Data And Masked-Board Targets

**Files:**
- Modify: `src/neuralchessengine/board/encoding.py`
- Create: `src/neuralchessengine/pretrain/schema.py`
- Create: `src/neuralchessengine/pretrain/data.py`
- Create: `src/neuralchessengine/pretrain/__init__.py`
- Test: `tests/unit/pretrain/test_data.py`

- [ ] **Step 1: Write the failing pretraining-data test**

```python
import torch

from neuralchessengine.board.encoding import MASK_TOKEN
from neuralchessengine.board.move_vocab import MOVE_VOCAB
from neuralchessengine.pretrain.data import build_pretrain_batch


def test_build_pretrain_batch_masks_occupied_squares_and_derives_targets() -> None:
    fens = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
    ]

    batch = build_pretrain_batch(fens, mask_probability=0.5, seed=7)

    assert batch.board.square_tokens.shape == (2, 64)
    assert batch.masked_square_targets.shape == (2, 64)
    assert batch.masked_square_mask.shape == (2, 64)
    assert batch.masked_square_mask.any(dim=1).all()
    assert torch.equal(batch.masked_square_targets[batch.masked_square_mask], batch.original_square_tokens[batch.masked_square_mask])
    assert torch.all(batch.board.square_tokens[batch.masked_square_mask] == MASK_TOKEN)
    assert batch.legal_move_targets.shape == (2, len(MOVE_VOCAB))
    assert batch.attack_map_targets.shape == (2, 64, 2)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_data.py -v`

Expected: FAIL because the `pretrain` package and `MASK_TOKEN` do not exist yet.

- [ ] **Step 3: Add the masked pretraining batch builder**

```python
MASK_TOKEN = 13
```

```python
@dataclass(frozen=True)
class PretrainBatch:
    board: BoardBatch
    original_square_tokens: torch.Tensor
    masked_square_targets: torch.Tensor
    masked_square_mask: torch.Tensor
    legal_move_targets: torch.Tensor
    attack_map_targets: torch.Tensor

    def to(self, device: torch.device) -> "PretrainBatch":
        return PretrainBatch(
            board=self.board.to(device),
            original_square_tokens=self.original_square_tokens.to(device),
            masked_square_targets=self.masked_square_targets.to(device),
            masked_square_mask=self.masked_square_mask.to(device),
            legal_move_targets=self.legal_move_targets.to(device),
            attack_map_targets=self.attack_map_targets.to(device),
        )
```

```python
def build_pretrain_batch(
    fens: list[str],
    mask_probability: float = 0.15,
    seed: int = 0,
) -> PretrainBatch:
    boards = [chess.Board(fen) for fen in fens]
    encoded = encode_fens(fens)
    original_square_tokens = encoded.square_tokens.clone()
    generator = torch.Generator().manual_seed(seed)
    random_mask = torch.rand(original_square_tokens.shape, generator=generator)
    occupied_mask = original_square_tokens != 0
    masked_square_mask = occupied_mask & (random_mask < mask_probability)
    for row_idx in range(masked_square_mask.shape[0]):
        if not masked_square_mask[row_idx].any():
            first_occupied = torch.nonzero(occupied_mask[row_idx], as_tuple=False)[0, 0]
            masked_square_mask[row_idx, first_occupied] = True
    masked_square_tokens = original_square_tokens.clone()
    masked_square_tokens[masked_square_mask] = MASK_TOKEN
    attack_map_targets = torch.tensor(
        [
            [[float(board.is_attacked_by(chess.WHITE, square)), float(board.is_attacked_by(chess.BLACK, square))] for square in chess.SQUARES]
            for board in boards
        ],
        dtype=torch.float32,
    )
    return PretrainBatch(
        board=BoardBatch(
            square_tokens=masked_square_tokens,
            global_features=encoded.global_features,
            legal_move_mask=encoded.legal_move_mask,
        ),
        original_square_tokens=original_square_tokens,
        masked_square_targets=original_square_tokens,
        masked_square_mask=masked_square_mask,
        legal_move_targets=encoded.legal_move_mask.to(torch.float32),
        attack_map_targets=attack_map_targets,
    )
```

- [ ] **Step 4: Run the data test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_data.py -v`

Expected: PASS.

### Task 2: Add A Shared-Backbone Representation Pretrainer

**Files:**
- Modify: `src/neuralchessengine/model/embeddings.py`
- Create: `src/neuralchessengine/pretrain/model.py`
- Test: `tests/unit/pretrain/test_model.py`

- [ ] **Step 1: Write the failing pretrainer-shape test**

```python
from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.data import build_pretrain_batch
from neuralchessengine.pretrain.model import RepresentationPretrainer


def test_representation_pretrainer_emits_pretraining_logits() -> None:
    fens = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
    ]
    batch = build_pretrain_batch(fens, mask_probability=0.5, seed=7)
    model = RepresentationPretrainer(ModelConfig())

    outputs = model(batch.board)

    assert outputs.masked_square_logits.shape == (2, 64, 13)
    assert outputs.legal_move_logits.shape == (2, batch.legal_move_targets.shape[1])
    assert outputs.attack_map_logits.shape == (2, 64, 2)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_model.py -v`

Expected: FAIL because `RepresentationPretrainer` does not exist yet.

- [ ] **Step 3: Add the pretraining model and mask-token embedding support**

```python
class SquareTokenEmbedder(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.square_embed = nn.Embedding(14, config.d_model)
        self.global_proj = nn.Linear(config.global_feature_dim, config.d_model)
        self.position_embed = nn.Embedding(config.seq_len, config.d_model)
```

```python
@dataclass(frozen=True)
class PretrainOutputs:
    masked_square_logits: torch.Tensor
    legal_move_logits: torch.Tensor
    attack_map_logits: torch.Tensor


class RepresentationPretrainer(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.embedder = SquareTokenEmbedder(config)
        self.trunk = TransformerTrunk(config)
        self.masked_square_head = nn.Linear(config.d_model, 13)
        self.legal_move_head = nn.Linear(config.d_model, config.move_vocab_size)
        self.attack_map_head = nn.Linear(config.d_model, 2)

    def forward(self, board) -> PretrainOutputs:
        tokens = self.embedder(board)
        encoded = self.trunk(tokens)
        square_tokens = encoded[:, 1:]
        pooled = encoded[:, 0]
        return PretrainOutputs(
            masked_square_logits=self.masked_square_head(square_tokens),
            legal_move_logits=self.legal_move_head(pooled),
            attack_map_logits=self.attack_map_head(square_tokens),
        )
```

- [ ] **Step 4: Run the model test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_model.py -v`

Expected: PASS.

### Task 3: Add Pretraining Losses And A CUDA Smoke Loop

**Files:**
- Create: `src/neuralchessengine/pretrain/losses.py`
- Create: `src/neuralchessengine/training/pretrain.py`
- Create: `scripts/run_pretrain_smoke.py`
- Test: `tests/unit/pretrain/test_losses.py`
- Test: `tests/integration/test_pretrain_smoke.py`

- [ ] **Step 1: Write the failing loss and smoke tests**

```python
from types import SimpleNamespace

import torch

from neuralchessengine.pretrain.losses import pretrain_loss


def test_pretrain_loss_reports_masked_legal_and_attack_components() -> None:
    outputs = SimpleNamespace(
        masked_square_logits=torch.tensor([[[0.0] * 13, [0.1] * 13]], dtype=torch.float32),
        legal_move_logits=torch.tensor([[0.2, -0.1]], dtype=torch.float32),
        attack_map_logits=torch.tensor([[[0.3, -0.2], [0.1, 0.4]]], dtype=torch.float32),
    )
    batch = SimpleNamespace(
        masked_square_targets=torch.tensor([[1, 2]], dtype=torch.long),
        masked_square_mask=torch.tensor([[True, False]]),
        legal_move_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        attack_map_targets=torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float32),
    )

    _, metrics = pretrain_loss(outputs, batch)

    assert "masked_square_loss" in metrics
    assert "legal_move_loss" in metrics
    assert "attack_map_loss" in metrics
```

```python
def test_pretrain_smoke_training_runs_on_cuda_fixture() -> None:
    from neuralchessengine.training.pretrain import run_pretrain_smoke

    metrics = run_pretrain_smoke(num_steps=2, batch_size=2)

    assert metrics["loss"] > 0.0
    assert metrics["masked_square_loss"] > 0.0
    assert metrics["legal_move_loss"] > 0.0
    assert metrics["attack_map_loss"] > 0.0
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_losses.py tests/integration/test_pretrain_smoke.py -v`

Expected: FAIL because the pretraining losses and smoke loop do not yet exist.

- [ ] **Step 3: Add the loss function and smoke-training loop**

```python
def pretrain_loss(outputs, batch):
    masked_logits = outputs.masked_square_logits[batch.masked_square_mask]
    masked_targets = batch.masked_square_targets[batch.masked_square_mask]
    masked_square = F.cross_entropy(masked_logits, masked_targets)
    legal_move = F.binary_cross_entropy_with_logits(outputs.legal_move_logits, batch.legal_move_targets)
    attack_map = F.binary_cross_entropy_with_logits(outputs.attack_map_logits, batch.attack_map_targets)
    loss = masked_square + legal_move + attack_map
    return loss, {
        "loss": loss.detach(),
        "masked_square_loss": masked_square.detach(),
        "legal_move_loss": legal_move.detach(),
        "attack_map_loss": attack_map.detach(),
    }
```

```python
def run_pretrain_smoke(num_steps: int = 4, batch_size: int = 2):
    device = require_cuda()
    fens = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
    ]
    batch = build_pretrain_batch([fens[idx % len(fens)] for idx in range(batch_size)], mask_probability=0.5, seed=7).to(device)
    model = RepresentationPretrainer(ModelConfig()).to(device)
    optimizer = build_optimizer(model, learning_rate=1e-3)

    metrics = {}
    for _ in range(num_steps):
        metrics = pretrain_step(model, optimizer, batch, device=device)
    return metrics
```

```python
from neuralchessengine.training.pretrain import run_pretrain_smoke


def main() -> None:
    print(run_pretrain_smoke())


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the final verification commands**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_data.py tests/unit/pretrain/test_model.py tests/unit/pretrain/test_losses.py tests/integration/test_pretrain_smoke.py -v && conda run -n chess python -m pytest tests/ -q && conda run -n chess python scripts/run_pretrain_smoke.py`

Expected: PASS, the full suite remains green, and the smoke script prints `loss`, `masked_square_loss`, `legal_move_loss`, and `attack_map_loss`.
