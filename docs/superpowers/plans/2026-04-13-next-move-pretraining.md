# Next-Move Pretraining Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train the history-aware Stage 1 pretraining backbone to predict the next recorded move from replayed game positions.

**Architecture:** Build a dedicated `GameHistory`-based next-move batch path that emits one example per non-terminal replayed position, extend `RepresentationPretrainer` with a pooled next-move head over the move vocabulary, and add a small CUDA smoke-training loop that exercises the new objective without entangling it with the existing FEN-only or repetition losses.

**Tech Stack:** Python 3.12 in conda environment `chess`, PyTorch 2.x with CUDA, `python-chess`, `pytest`

---

### Task 1: Add A Next-Move Batch Builder From Replayed Games

**Files:**
- Create: `src/neuralchessengine/pretrain/next_move.py`
- Modify: `src/neuralchessengine/pretrain/__init__.py`
- Test: `tests/unit/pretrain/test_next_move_data.py`

- [ ] **Step 1: Write the failing next-move batch test**

```python
import chess

from neuralchessengine.board.history import GameHistory
from neuralchessengine.board.move_vocab import move_to_index
from neuralchessengine.pretrain.next_move import build_next_move_pretrain_batch


def test_build_next_move_pretrain_batch_aligns_positions_with_next_moves() -> None:
    game = GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("e2e4", "e7e5", "g1f3"),
    )

    batch = build_next_move_pretrain_batch([game], history_len=8)

    assert batch.next_move_targets.tolist() == [
        move_to_index("e2e4"),
        move_to_index("e7e5"),
        move_to_index("g1f3"),
    ]
    assert batch.board.square_tokens.shape[0] == 3
    assert not batch.board.history_mask[0].any()
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_next_move_data.py -v`

Expected: FAIL because the next-move batch builder does not exist yet.

- [ ] **Step 3: Add the next-move batch dataclass and builder**

```python
@dataclass(frozen=True)
class NextMovePretrainBatch:
    board: BoardBatch
    next_move_targets: torch.Tensor

    def to(self, device: torch.device) -> "NextMovePretrainBatch":
        return NextMovePretrainBatch(
            board=self.board.to(device),
            next_move_targets=self.next_move_targets.to(device),
        )
```

```python
def build_next_move_pretrain_batch(
    games: list[GameHistory],
    history_len: int = 8,
) -> NextMovePretrainBatch:
    if not games:
        raise ValueError("build_next_move_pretrain_batch requires at least one game")
    positions = []
    targets: list[int] = []
    for game in games:
        if not game.moves:
            raise ValueError("build_next_move_pretrain_batch requires at least one move per game")
        replayed = replay_game_history(game, history_len=history_len)
        positions.extend(replayed[:-1])
        targets.extend(move_to_index(uci) for uci in game.moves)
    return NextMovePretrainBatch(
        board=encode_history_positions(positions, history_len=history_len),
        next_move_targets=torch.tensor(targets, dtype=torch.long),
    )
```

- [ ] **Step 4: Run the next-move batch test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_next_move_data.py -v`

Expected: PASS.

- [ ] **Step 5: Commit the next-move batch builder**

Run: `git add src/neuralchessengine/pretrain/next_move.py src/neuralchessengine/pretrain/__init__.py tests/unit/pretrain/test_next_move_data.py && git commit -m "feat: add next-move pretraining batch"`

Expected: the commit succeeds with the new next-move batch path staged.

### Task 2: Add A Pooled Next-Move Head To The Pretrainer

**Files:**
- Modify: `src/neuralchessengine/pretrain/model.py`
- Test: `tests/unit/pretrain/test_next_move_model.py`
- Modify: `tests/unit/pretrain/test_model.py`

- [ ] **Step 1: Write the failing next-move head test**

```python
import chess

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.pretrain.next_move import build_next_move_pretrain_batch


def test_representation_pretrainer_emits_next_move_logits() -> None:
    game = GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("e2e4", "e7e5", "g1f3"),
    )
    batch = build_next_move_pretrain_batch([game], history_len=8)
    model = RepresentationPretrainer(ModelConfig())

    outputs = model(batch.board)

    assert outputs.next_move_logits.shape == (len(batch.next_move_targets), ModelConfig().move_vocab_size)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_next_move_model.py tests/unit/pretrain/test_model.py -v`

Expected: FAIL because `RepresentationPretrainer` does not yet expose next-move logits.

- [ ] **Step 3: Add the next-move head and output field**

```python
@dataclass(frozen=True)
class PretrainOutputs:
    masked_square_logits: torch.Tensor
    legal_move_logits: torch.Tensor
    attack_map_logits: torch.Tensor
    material_summary_logits: torch.Tensor
    king_safety_logits: torch.Tensor
    repetition_logits: torch.Tensor
    next_move_logits: torch.Tensor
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
        self.repetition_head = nn.Linear(config.d_model, 3)
        self.next_move_head = nn.Linear(config.d_model, config.move_vocab_size)

    def forward(self, board) -> PretrainOutputs:
        tokens = self.embedder(board)
        encoded = self.trunk(tokens, padding_mask=board.padding_mask())
        square_tokens = encoded[:, 1:65]
        pooled = encoded[:, 0]
        return PretrainOutputs(
            masked_square_logits=self.masked_square_head(square_tokens),
            legal_move_logits=self.legal_move_head(pooled),
            attack_map_logits=self.attack_map_head(square_tokens),
            material_summary_logits=self.material_summary_head(pooled).view(pooled.shape[0], 10, 9),
            king_safety_logits=self.king_safety_head(pooled).view(pooled.shape[0], 2, 5),
            repetition_logits=self.repetition_head(pooled),
            next_move_logits=self.next_move_head(pooled),
        )
```

- [ ] **Step 4: Run the next-move head tests to verify they pass**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_next_move_model.py tests/unit/pretrain/test_model.py -v`

Expected: PASS.

- [ ] **Step 5: Commit the next-move pretrainer head**

Run: `git add src/neuralchessengine/pretrain/model.py tests/unit/pretrain/test_next_move_model.py tests/unit/pretrain/test_model.py && git commit -m "feat: add next-move pretraining head"`

Expected: the commit succeeds with the new pooled next-move head staged.

### Task 3: Add Next-Move Loss, Training Step, And CUDA Smoke Verification

**Files:**
- Create: `src/neuralchessengine/training/next_move_pretrain.py`
- Create: `scripts/run_next_move_pretrain_smoke.py`
- Test: `tests/unit/pretrain/test_next_move_loss.py`
- Test: `tests/integration/test_next_move_pretrain_smoke.py`

- [ ] **Step 1: Write the failing next-move loss and smoke tests**

```python
import math
from types import SimpleNamespace

import torch

from neuralchessengine.training.next_move_pretrain import next_move_pretrain_loss


def test_next_move_pretrain_loss_reports_component() -> None:
    outputs = SimpleNamespace(next_move_logits=torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float32))
    batch = SimpleNamespace(next_move_targets=torch.tensor([2], dtype=torch.long))

    _, metrics = next_move_pretrain_loss(outputs, batch)

    assert "loss" in metrics
    assert "next_move_loss" in metrics
    assert math.isfinite(float(metrics["next_move_loss"]))
```

```python
import math

from neuralchessengine.training.next_move_pretrain import run_next_move_pretrain_smoke


def test_next_move_pretrain_smoke_training_runs_on_cuda_fixture() -> None:
    metrics = run_next_move_pretrain_smoke(num_steps=2)

    assert math.isfinite(metrics["loss"])
    assert math.isfinite(metrics["next_move_loss"])
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_next_move_loss.py tests/integration/test_next_move_pretrain_smoke.py -v`

Expected: FAIL because the next-move loss and training path do not exist yet.

- [ ] **Step 3: Add the next-move loss, train step, and smoke runner**

```python
def next_move_pretrain_loss(outputs, batch):
    next_move = F.cross_entropy(outputs.next_move_logits, batch.next_move_targets)
    return next_move, {
        "loss": next_move.detach(),
        "next_move_loss": next_move.detach(),
    }
```

```python
_NEXT_MOVE_GAMES = [
    GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("e2e4", "e7e5", "g1f3", "b8c6"),
    ),
]


def run_next_move_pretrain_smoke(num_steps: int = 4):
    device = require_cuda()
    config = ModelConfig()
    batch = build_next_move_pretrain_batch(_NEXT_MOVE_GAMES, history_len=config.history_len).to(device)
    model = RepresentationPretrainer(config).to(device)
    optimizer = build_optimizer(model, learning_rate=1e-3)
    metrics = {}
    for _ in range(num_steps):
        metrics = next_move_pretrain_step(model, optimizer, batch, device=device)
    return metrics
```

```python
from neuralchessengine.training.next_move_pretrain import run_next_move_pretrain_smoke


def main() -> None:
    print(run_next_move_pretrain_smoke())


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the final verification commands**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_next_move_data.py tests/unit/pretrain/test_next_move_model.py tests/unit/pretrain/test_next_move_loss.py tests/integration/test_next_move_pretrain_smoke.py -v && conda run -n chess python -m pytest tests/ -q && conda run -n chess python scripts/run_next_move_pretrain_smoke.py && conda run -n chess python scripts/run_repetition_pretrain_smoke.py && conda run -n chess python scripts/run_pretrain_smoke.py`

Expected: PASS, the full suite remains green, and the next-move smoke script prints `next_move_loss`.

- [ ] **Step 5: Commit the next-move training path**

Run: `git add src/neuralchessengine/training/next_move_pretrain.py scripts/run_next_move_pretrain_smoke.py tests/unit/pretrain/test_next_move_loss.py tests/integration/test_next_move_pretrain_smoke.py && git commit -m "feat: add next-move pretraining smoke loop"`

Expected: the commit succeeds with the new next-move training path staged.
