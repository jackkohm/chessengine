# Minimal PyTorch Neural Chess Prototype Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the first executable slice of `program.md`: a CUDA-backed PyTorch prototype that encodes chess positions into square-token batches, runs a recurrent transformer with policy/distributional value/uncertainty/halting heads, and can train/evaluate on small supervised trace fixtures.

**Architecture:** Keep `python-chess` at preprocessing and validation boundaries only, and keep all hot-path tensor work in PyTorch on CUDA. The codebase is split into `runtime`, `board`, `data`, `model`, `training`, and `eval`; Plan A stays plain `torch.nn` and `torch.optim` so debugging is easy, and defers `torch.compile`, Lightning, distributed training, branch generation, and self-play to later plans.

**Tech Stack:** Python 3.12 in conda environment `chess`, PyTorch 2.x with CUDA, `python-chess`, NumPy, `pytest`

**Command Convention:** Every Python command in this plan must run inside the `chess` environment. Prefer `conda run -n chess ...` in scripts and verification commands so the environment requirement is explicit and reproducible.

**Commit Convention:** Commit steps in this plan are conditional. Perform the `git add` and `git commit` commands only when the user explicitly asks for a commit; otherwise finish the code and verification work for the task and leave the changes uncommitted.

---

## Scope Decomposition

`program.md` is too large for one executable plan. Execute it as four plans:

1. **Plan A (this document):** bootstrap the repo and deliver a CUDA-ready recurrent transformer baseline with square-token encoding, a fixed move vocabulary, distributional value heads, uncertainty, halting, synthetic trace data, and a smoke train/eval loop.
2. **Plan B:** replace synthetic fixtures with real multi-budget engine traces and add large-scale trace ingestion plus search-trace distillation curricula.
3. **Plan C:** add structured branch generation, latent branch memory, and the optional micro-planner feedback loop.
4. **Plan D:** add self-play fine-tuning, compute-allocation tuning, ablation harnesses, and the full neural stress-test benchmark.

Do not start Plans B-D until Plan A is green and benchmarked.

## File Structure

- `environment.yml` - authoritative conda environment definition for `chess`
- `pyproject.toml` - package metadata and pytest configuration
- `.gitignore` - Python caches, checkpoints, local datasets, and experiment artifacts
- `scripts/verify_cuda.py` - assert CUDA availability and print device inventory
- `scripts/run_smoke_train.py` - one-command synthetic training smoke run
- `src/neuralchessengine/__init__.py` - package marker
- `src/neuralchessengine/config.py` - dataclass configs for model and training
- `src/neuralchessengine/runtime/__init__.py` - runtime package marker
- `src/neuralchessengine/runtime/device.py` - CUDA detection helpers
- `src/neuralchessengine/board/__init__.py` - board package marker
- `src/neuralchessengine/board/state.py` - immutable board batch containers
- `src/neuralchessengine/board/move_vocab.py` - fixed UCI move vocabulary and index helpers
- `src/neuralchessengine/board/encoding.py` - FEN-to-token/global-feature/legal-mask conversion
- `src/neuralchessengine/data/__init__.py` - data package marker
- `src/neuralchessengine/data/schema.py` - trace batch definitions
- `src/neuralchessengine/data/batch.py` - collation utilities that turn examples into torch batches
- `src/neuralchessengine/data/synthetic.py` - deterministic trace fixtures for smoke tests
- `src/neuralchessengine/model/__init__.py` - model package marker
- `src/neuralchessengine/model/embeddings.py` - square-token and global-feature embeddings
- `src/neuralchessengine/model/transformer.py` - transformer blocks and trunk
- `src/neuralchessengine/model/heads.py` - policy and distributional output heads
- `src/neuralchessengine/model/recurrent.py` - shared-weight recurrent planning wrapper
- `src/neuralchessengine/training/__init__.py` - training package marker
- `src/neuralchessengine/training/losses.py` - masked policy, value, uncertainty, and halting losses
- `src/neuralchessengine/training/train_step.py` - optimizer construction and training step
- `src/neuralchessengine/training/supervised.py` - smoke training loop on synthetic data
- `src/neuralchessengine/eval/__init__.py` - evaluation package marker
- `src/neuralchessengine/eval/metrics.py` - top-1 policy accuracy, uncertainty, and halting metrics
- `tests/smoke/test_torch_cuda.py` - hard gate that the project is running on CUDA
- `tests/unit/board/test_encoding.py` - board encoding and move mask tests
- `tests/unit/data/test_batch.py` - synthetic trace batching tests
- `tests/unit/model/test_heads.py` - baseline planner shapes, finite policy on legal moves, position-embedding regression, terminal `ValueError`
- `tests/unit/model/test_recurrent.py` - recurrent loop and halting tests
- `tests/unit/training/test_train_step.py` - training-step tests
- `tests/integration/test_smoke_train.py` - end-to-end synthetic training smoke test

Deferred until later plans:

- `src/neuralchessengine/planning/branch_generator.py`
- `src/neuralchessengine/planning/branch_memory.py`
- `src/neuralchessengine/planning/micro_planner.py`
- `src/neuralchessengine/selfplay/arena.py`
- `benchmarks/neural_stress_suite.yaml`

### Task 1: Bootstrap The Repository And Enforce CUDA Runtime

**Files:**
- Create: `environment.yml`
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/neuralchessengine/__init__.py`
- Create: `src/neuralchessengine/runtime/__init__.py`
- Create: `src/neuralchessengine/runtime/device.py`
- Create: `scripts/verify_cuda.py`
- Test: `tests/smoke/test_torch_cuda.py`

- [ ] **Step 1: Initialize git, define the conda environment, and create package metadata**

```yaml
name: chess
channels:
  - pytorch
  - nvidia
  - conda-forge
dependencies:
  - python=3.12
  - pip
  - pytorch
  - pytorch-cuda
  - numpy
  - pip:
      - python-chess
      - pytest
```

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "neuralchessengine"
version = "0.1.0"
description = "PyTorch-first neural chess research engine"
readme = "program.md"
requires-python = ">=3.12"

[tool.hatch.build.targets.wheel]
packages = ["src/neuralchessengine"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
```

```gitignore
.venv/
__pycache__/
.pytest_cache/
*.pyc
checkpoints/
data/
wandb/
```

```python
"""Neural chess engine package."""
```

```python
"""Runtime helpers for device selection and execution environment checks."""
```

Run:

```bash
git init
mkdir -p src/neuralchessengine/runtime scripts tests/smoke
conda env update -n chess -f environment.yml --prune
conda run -n chess python -m pip install -e .
```

Expected: `.git/` exists, the `chess` environment contains PyTorch and `python-chess`, and `conda run -n chess python -m pip install -e .` exits `0`.

- [ ] **Step 2: Write the failing CUDA smoke test**

```python
from neuralchessengine.runtime.device import default_device_type, require_cuda


def test_torch_uses_cuda_backend() -> None:
    assert default_device_type() == "cuda"
    require_cuda()
```

- [ ] **Step 3: Run the smoke test to verify it fails for the expected reason**

Run: `conda run -n chess python -m pytest tests/smoke/test_torch_cuda.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'neuralchessengine.runtime.device'`

- [ ] **Step 4: Write the minimal CUDA runtime helper and verification script**

```python
import torch


def default_device_type() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("Expected CUDA backend, but torch.cuda.is_available() is False")
    return torch.device("cuda")
```

```python
from neuralchessengine.runtime.device import require_cuda
import torch


def main() -> None:
    device = require_cuda()
    print(
        {
            "device_type": device.type,
            "device_count": torch.cuda.device_count(),
            "device_name": torch.cuda.get_device_name(0),
        }
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run the smoke checks to verify the runtime is pinned to CUDA**

Run: `conda run -n chess python -m pytest tests/smoke/test_torch_cuda.py -v && conda run -n chess python scripts/verify_cuda.py`

Expected: PASS and the script prints a dictionary whose `device_type` is `"cuda"`.

- [ ] **Step 6: Commit if explicitly requested**

```bash
git add environment.yml pyproject.toml .gitignore src/neuralchessengine/__init__.py src/neuralchessengine/runtime/__init__.py src/neuralchessengine/runtime/device.py scripts/verify_cuda.py tests/smoke/test_torch_cuda.py
git commit -m "chore: bootstrap pytorch neural chess prototype"
```

### Task 2: Add Square-Token Encoding And Fixed Legal-Move Masks

**Files:**
- Create: `src/neuralchessengine/board/__init__.py`
- Create: `src/neuralchessengine/board/state.py`
- Create: `src/neuralchessengine/board/move_vocab.py`
- Create: `src/neuralchessengine/board/encoding.py`
- Test: `tests/unit/board/test_encoding.py`

- [ ] **Step 1: Write the failing board-encoding test**

The eighth global feature must be reconstructible from FEN alone (for example, an en-passant-target flag via `board.ep_square is not None`). Do not use `board.is_repetition(2)` when encoding from bare FEN strings, because repetition history is not present in FEN.

```python
import chess
import pytest

from neuralchessengine.board.encoding import encode_fens
from neuralchessengine.board.move_vocab import move_to_index


def _square_index(file_idx: int, rank_idx: int) -> int:
    return chess.square(file_idx, rank_idx)


def test_encode_fens_returns_square_tokens_globals_and_legal_mask() -> None:
    batch = encode_fens([chess.STARTING_FEN, "4k3/8/8/8/8/8/4K3/8 w - - 0 1"])

    assert batch.square_tokens.shape == (2, 64)
    assert batch.global_features.shape == (2, 8)
    assert batch.legal_move_mask.shape[0] == 2
    assert bool(batch.legal_move_mask[0, move_to_index("e2e4")])


def test_encode_fens_starting_position_tokens_and_globals_match_fen() -> None:
    batch = encode_fens([chess.STARTING_FEN])
    tokens = batch.square_tokens[0]

    e1 = _square_index(4, 0)
    e8 = _square_index(4, 7)
    assert tokens[e1].item() == 6  # K
    assert tokens[e8].item() == 12  # k
    assert tokens[0].item() == 4  # a1 rook (R)

    g = batch.global_features[0]
    assert g[0].item() == pytest.approx(1.0)  # white to move
    assert g[1].item() == pytest.approx(1.0)  # W O-O
    assert g[2].item() == pytest.approx(1.0)  # W O-O-O
    assert g[3].item() == pytest.approx(1.0)  # B O-O
    assert g[4].item() == pytest.approx(1.0)  # B O-O-O
    assert g[5].item() == pytest.approx(0.0)  # halfmove / 100
    assert g[6].item() == pytest.approx(1.0 / 200.0)  # fullmove / 200
    assert g[7].item() == pytest.approx(0.0)  # no en-passant square in FEN


def test_legal_move_mask_excludes_illegal_move() -> None:
    batch = encode_fens([chess.STARTING_FEN])
    assert not bool(batch.legal_move_mask[0, move_to_index("e2e5")])


def test_legal_move_mask_includes_promotion_when_applicable() -> None:
    batch = encode_fens(["2k5/4P3/8/8/8/8/8/4K3 w - - 0 1"])
    assert bool(batch.legal_move_mask[0, move_to_index("e7e8q")])


def test_en_passant_global_feature_set_when_fen_has_ep_square() -> None:
    board = chess.Board()
    for uci in ("e2e4", "a7a6", "e4e5", "d7d5"):
        board.push_uci(uci)
    assert board.ep_square is not None
    batch = encode_fens([board.fen()])
    assert batch.global_features[0, 7].item() == pytest.approx(1.0)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/board/test_encoding.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'neuralchessengine.board'`

- [ ] **Step 3: Write the board batch container, move vocabulary, and encoder**

```python
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BoardBatch:
    square_tokens: torch.Tensor
    global_features: torch.Tensor
    legal_move_mask: torch.Tensor

    def to(self, device: torch.device) -> "BoardBatch":
        return BoardBatch(
            square_tokens=self.square_tokens.to(device),
            global_features=self.global_features.to(device),
            legal_move_mask=self.legal_move_mask.to(device),
        )
```

```python
import chess
import numpy as np

PROMOTIONS = ("q", "r", "b", "n")


def _build_vocab() -> tuple[str, ...]:
    moves: set[str] = set()
    for from_sq in chess.SQUARES:
        from_name = chess.square_name(from_sq)
        for to_sq in chess.SQUARES:
            if from_sq == to_sq:
                continue
            to_name = chess.square_name(to_sq)
            moves.add(f"{from_name}{to_name}")
            if chess.square_rank(from_sq) in (1, 6) and chess.square_rank(to_sq) in (0, 7):
                for promo in PROMOTIONS:
                    moves.add(f"{from_name}{to_name}{promo}")
    return tuple(sorted(moves))


MOVE_VOCAB = _build_vocab()
MOVE_TO_INDEX = {uci: idx for idx, uci in enumerate(MOVE_VOCAB)}


def move_to_index(uci: str) -> int:
    return MOVE_TO_INDEX[uci]


def legal_move_mask(board: chess.Board) -> np.ndarray:
    mask = np.zeros(len(MOVE_VOCAB), dtype=np.bool_)
    for move in board.legal_moves:
        mask[MOVE_TO_INDEX[move.uci()]] = True
    return mask
```

```python
import chess
import numpy as np
import torch

from neuralchessengine.board.move_vocab import legal_move_mask
from neuralchessengine.board.state import BoardBatch

PIECE_TO_TOKEN = {
    None: 0,
    "P": 1,
    "N": 2,
    "B": 3,
    "R": 4,
    "Q": 5,
    "K": 6,
    "p": 7,
    "n": 8,
    "b": 9,
    "r": 10,
    "q": 11,
    "k": 12,
}


def _encode_square_tokens(board: chess.Board) -> np.ndarray:
    tokens = [
        PIECE_TO_TOKEN[board.piece_at(square).symbol() if board.piece_at(square) else None]
        for square in chess.SQUARES
    ]
    return np.asarray(tokens, dtype=np.int64)


def _encode_global_features(board: chess.Board) -> np.ndarray:
    return np.asarray(
        [
            float(board.turn),
            float(board.has_kingside_castling_rights(chess.WHITE)),
            float(board.has_queenside_castling_rights(chess.WHITE)),
            float(board.has_kingside_castling_rights(chess.BLACK)),
            float(board.has_queenside_castling_rights(chess.BLACK)),
            board.halfmove_clock / 100.0,
            board.fullmove_number / 200.0,
            float(board.ep_square is not None),
        ],
        dtype=np.float32,
    )


def encode_fens(fens: list[str]) -> BoardBatch:
    boards = [chess.Board(fen) for fen in fens]
    square_tokens = np.stack([_encode_square_tokens(board) for board in boards], axis=0)
    global_features = np.stack([_encode_global_features(board) for board in boards], axis=0)
    masks = np.stack([legal_move_mask(board) for board in boards], axis=0)
    return BoardBatch(
        square_tokens=torch.from_numpy(square_tokens),
        global_features=torch.from_numpy(global_features),
        legal_move_mask=torch.from_numpy(masks),
    )
```

- [ ] **Step 4: Run the encoding test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/board/test_encoding.py -v`

Expected: PASS.

- [ ] **Step 5: Commit if explicitly requested**

```bash
git add src/neuralchessengine/board/__init__.py src/neuralchessengine/board/state.py src/neuralchessengine/board/move_vocab.py src/neuralchessengine/board/encoding.py tests/unit/board/test_encoding.py
git commit -m "feat: add board encoding and move masks"
```

### Task 3: Define Trace Batches And Deterministic Synthetic Fixtures

**Files:**
- Create: `src/neuralchessengine/data/__init__.py`
- Create: `src/neuralchessengine/data/schema.py`
- Create: `src/neuralchessengine/data/batch.py`
- Create: `src/neuralchessengine/data/synthetic.py`
- Test: `tests/unit/data/test_batch.py`

- [ ] **Step 1: Write the failing synthetic-batch test**

```python
from neuralchessengine.data.synthetic import build_synthetic_trace_batch


def test_synthetic_trace_batch_matches_model_contract() -> None:
    batch = build_synthetic_trace_batch(batch_size=4)

    assert batch.board.square_tokens.shape == (4, 64)
    assert batch.policy_targets.shape[0] == 4
    assert batch.wdl_targets.shape == (4, 3)
    assert batch.move_quality_targets.shape == (4, 8)
    assert batch.collapse_targets.shape == (4, 4)
    assert batch.uncertainty_targets.shape == (4,)
    assert batch.halting_targets.shape == (4,)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/data/test_batch.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'neuralchessengine.data'`

- [ ] **Step 3: Write the trace batch schema, collator, and deterministic fixtures**

```python
from dataclasses import dataclass

import torch

from neuralchessengine.board.state import BoardBatch


@dataclass(frozen=True)
class TraceBatch:
    board: BoardBatch
    policy_targets: torch.Tensor
    wdl_targets: torch.Tensor
    move_quality_targets: torch.Tensor
    collapse_targets: torch.Tensor
    uncertainty_targets: torch.Tensor
    halting_targets: torch.Tensor

    def to(self, device: torch.device) -> "TraceBatch":
        return TraceBatch(
            board=self.board.to(device),
            policy_targets=self.policy_targets.to(device),
            wdl_targets=self.wdl_targets.to(device),
            move_quality_targets=self.move_quality_targets.to(device),
            collapse_targets=self.collapse_targets.to(device),
            uncertainty_targets=self.uncertainty_targets.to(device),
            halting_targets=self.halting_targets.to(device),
        )
```

```python
import torch
import torch.nn.functional as F

from neuralchessengine.data.schema import TraceBatch


def collate_trace_batch(
    board,
    policy_indices: torch.Tensor,
    wdl_targets: torch.Tensor,
    move_quality_targets: torch.Tensor,
    collapse_targets: torch.Tensor,
    uncertainty_targets: torch.Tensor,
    halting_targets: torch.Tensor,
    vocab_size: int,
) -> TraceBatch:
    policy_targets = F.one_hot(policy_indices, num_classes=vocab_size).to(torch.float32)
    return TraceBatch(
        board=board,
        policy_targets=policy_targets,
        wdl_targets=wdl_targets,
        move_quality_targets=move_quality_targets,
        collapse_targets=collapse_targets,
        uncertainty_targets=uncertainty_targets,
        halting_targets=halting_targets,
    )
```

```python
import torch

from neuralchessengine.board.encoding import encode_fens
from neuralchessengine.board.move_vocab import MOVE_VOCAB, move_to_index
from neuralchessengine.data.batch import collate_trace_batch

_TRACE_FIXTURES = [
    {
        "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "best_move": "c7c5",
        "wdl": [0.33, 0.34, 0.33],
        "move_quality": [0, 0, 0, 0, 1, 0, 0, 0],
        "collapse": [0, 1, 0, 0],
        "uncertainty": 0.35,
        "halting": 0.0,
    },
    {
        "fen": "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
        "best_move": "g2g3",
        "wdl": [0.10, 0.80, 0.10],
        "move_quality": [0, 0, 1, 0, 0, 0, 0, 0],
        "collapse": [1, 0, 0, 0],
        "uncertainty": 0.05,
        "halting": 1.0,
    },
]


def build_synthetic_trace_batch(batch_size: int = 4):
    fixtures = [_TRACE_FIXTURES[idx % len(_TRACE_FIXTURES)] for idx in range(batch_size)]
    board = encode_fens([fixture["fen"] for fixture in fixtures])
    policy_indices = torch.tensor([move_to_index(fixture["best_move"]) for fixture in fixtures], dtype=torch.long)
    wdl_targets = torch.tensor([fixture["wdl"] for fixture in fixtures], dtype=torch.float32)
    move_quality_targets = torch.tensor([fixture["move_quality"] for fixture in fixtures], dtype=torch.float32)
    collapse_targets = torch.tensor([fixture["collapse"] for fixture in fixtures], dtype=torch.float32)
    uncertainty_targets = torch.tensor([fixture["uncertainty"] for fixture in fixtures], dtype=torch.float32)
    halting_targets = torch.tensor([fixture["halting"] for fixture in fixtures], dtype=torch.float32)
    return collate_trace_batch(
        board=board,
        policy_indices=policy_indices,
        wdl_targets=wdl_targets,
        move_quality_targets=move_quality_targets,
        collapse_targets=collapse_targets,
        uncertainty_targets=uncertainty_targets,
        halting_targets=halting_targets,
        vocab_size=len(MOVE_VOCAB),
    )
```

- [ ] **Step 4: Run the synthetic-batch test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/data/test_batch.py -v`

Expected: PASS.

- [ ] **Step 5: Commit if explicitly requested**

```bash
git add src/neuralchessengine/data/__init__.py src/neuralchessengine/data/schema.py src/neuralchessengine/data/batch.py src/neuralchessengine/data/synthetic.py tests/unit/data/test_batch.py
git commit -m "feat: add synthetic trace batches"
```

### Task 4: Build The Baseline Transformer And Distributional Heads

**Contract (baseline planner):**

- **Position:** The trunk is permutation-invariant unless each of the 65 sequence positions (global + 64 squares in fixed `chess.SQUARES` order) carries **explicit learned position embeddings** added to token embeddings. Piece identity alone is not sufficient.
- **Terminal positions:** If a batch row has **no legal moves**, the planner **must not** return an all-`-inf` policy row (which yields `NaN` under softmax). Callers must filter terminal lines or handle them elsewhere; `OutputHeads.forward` **raises `ValueError`** with a clear message when any row has an all-false `legal_move_mask`.
- **Tests:** Besides output shapes, unit tests should assert (1) finite policy logits on legal moves, (2) that zeroing the position table changes the embedder output (guards the position path), and (3) the terminal-position error.

**Files:**
- Create: `src/neuralchessengine/config.py`
- Create: `src/neuralchessengine/model/__init__.py`
- Create: `src/neuralchessengine/model/embeddings.py`
- Create: `src/neuralchessengine/model/transformer.py`
- Create: `src/neuralchessengine/model/heads.py`
- Test: `tests/unit/model/test_heads.py`

- [ ] **Step 1: Write the failing baseline-model test**

```python
import pytest
import torch

from neuralchessengine.board.move_vocab import MOVE_VOCAB
from neuralchessengine.board.state import BoardBatch
from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.model.heads import BaselinePlanner


def test_baseline_model_emits_policy_and_distributional_values() -> None:
    batch = build_synthetic_trace_batch(batch_size=2).board
    model = BaselinePlanner(ModelConfig())
    outputs = model(batch)

    assert outputs.policy_logits.shape == (2, batch.legal_move_mask.shape[1])
    assert outputs.wdl_logits.shape == (2, 3)
    assert outputs.move_quality_logits.shape == (2, 8)
    assert outputs.collapse_logits.shape == (2, 4)


def test_policy_logits_finite_on_legal_moves() -> None:
    batch = build_synthetic_trace_batch(batch_size=2).board
    model = BaselinePlanner(ModelConfig())
    outputs = model(batch)
    assert torch.isfinite(outputs.policy_logits[batch.legal_move_mask]).all()


def test_learned_position_embedding_changes_token_sequence() -> None:
    batch = build_synthetic_trace_batch(batch_size=1).board
    model = BaselinePlanner(ModelConfig())
    with torch.no_grad():
        full = model.embedder(batch)
        saved = model.embedder.position_embed.weight.clone()
        model.embedder.position_embed.weight.zero_()
        no_pos = model.embedder(batch)
        model.embedder.position_embed.weight.copy_(saved)
    assert not torch.allclose(full, no_pos)


def test_terminal_position_raises_clear_error() -> None:
    model = BaselinePlanner(ModelConfig())
    board = BoardBatch(
        square_tokens=torch.zeros(1, 64, dtype=torch.long),
        global_features=torch.zeros(1, 8, dtype=torch.float32),
        legal_move_mask=torch.zeros(1, len(MOVE_VOCAB), dtype=torch.bool),
    )
    with pytest.raises(ValueError, match="Policy head requires"):
        model(board)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/model/test_heads.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'neuralchessengine.model'`

- [ ] **Step 3: Write the model config, embedder, transformer trunk, and baseline planner**

```python
from dataclasses import dataclass

from neuralchessengine.board.move_vocab import MOVE_VOCAB


@dataclass(frozen=True)
class ModelConfig:
    move_vocab_size: int = len(MOVE_VOCAB)
    # One global token plus 64 board squares (fixed square order).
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
```

```python
import torch
from torch import nn


class SquareTokenEmbedder(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.square_embed = nn.Embedding(13, config.d_model)
        self.global_proj = nn.Linear(config.global_feature_dim, config.d_model)
        self.position_embed = nn.Embedding(config.seq_len, config.d_model)

    def forward(self, board) -> torch.Tensor:
        square_emb = self.square_embed(board.square_tokens)
        global_token = self.global_proj(board.global_features).unsqueeze(1)
        tokens = torch.cat([global_token, square_emb], dim=1)
        batch_size, seq_len, _ = tokens.shape
        positions = torch.arange(seq_len, device=tokens.device, dtype=torch.long).unsqueeze(0).expand(
            batch_size, -1
        )
        return tokens + self.position_embed(positions)
```

```python
from torch import nn


class TransformerTrunk(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.num_heads,
            dim_feedforward=config.ffn_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=config.num_layers)
        self.norm = nn.LayerNorm(config.d_model)

    def forward(self, tokens):
        return self.norm(self.encoder(tokens))
```

```python
from dataclasses import dataclass

import torch
from torch import nn

from neuralchessengine.model.embeddings import SquareTokenEmbedder
from neuralchessengine.model.transformer import TransformerTrunk


@dataclass(frozen=True)
class PlannerOutputs:
    policy_logits: torch.Tensor
    wdl_logits: torch.Tensor
    move_quality_logits: torch.Tensor
    collapse_logits: torch.Tensor


class OutputHeads(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.policy_head = nn.Linear(config.d_model, config.move_vocab_size)
        self.wdl_head = nn.Linear(config.d_model, 3)
        self.move_quality_head = nn.Linear(config.d_model, config.move_quality_bins)
        self.collapse_head = nn.Linear(config.d_model, config.collapse_bins)

    def forward(self, pooled, legal_move_mask) -> PlannerOutputs:
        if not legal_move_mask.any(dim=-1).all():
            raise ValueError(
                "Policy head requires at least one legal move in every batch row; "
                "terminal or zero-move positions must be filtered or handled before forward."
            )
        raw_policy = self.policy_head(pooled)
        masked_policy = raw_policy.masked_fill(~legal_move_mask, float("-inf"))
        return PlannerOutputs(
            policy_logits=masked_policy,
            wdl_logits=self.wdl_head(pooled),
            move_quality_logits=self.move_quality_head(pooled),
            collapse_logits=self.collapse_head(pooled),
        )


class BaselinePlanner(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.embedder = SquareTokenEmbedder(config)
        self.trunk = TransformerTrunk(config)
        self.heads = OutputHeads(config)

    def forward(self, board) -> PlannerOutputs:
        tokens = self.embedder(board)
        encoded = self.trunk(tokens)
        pooled = encoded[:, 0]
        return self.heads(pooled, board.legal_move_mask)
```

- [ ] **Step 4: Run the baseline-model test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/model/test_heads.py -v`

Expected: PASS.

- [ ] **Step 5: Commit if explicitly requested**

```bash
git add src/neuralchessengine/config.py src/neuralchessengine/model/__init__.py src/neuralchessengine/model/embeddings.py src/neuralchessengine/model/transformer.py src/neuralchessengine/model/heads.py tests/unit/model/test_heads.py
git commit -m "feat: add baseline transformer planner"
```

### Task 5: Add Shared-Weight Recurrent Planning, Uncertainty, And Halting

**Note:** When extending `OutputHeads`, preserve the Task 4 `legal_move_mask` validation (`ValueError` when any row has no legal moves) before building the masked policy.

**Files:**
- Modify: `src/neuralchessengine/model/heads.py`
- Create: `src/neuralchessengine/model/recurrent.py`
- Test: `tests/unit/model/test_recurrent.py`

- [ ] **Step 1: Write the failing recurrent-planner test**

```python
import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.model.recurrent import PlannerStep, RecurrentPlanner


def test_recurrent_planner_returns_per_step_policy_and_halting_traces() -> None:
    batch = build_synthetic_trace_batch(batch_size=2).board
    model = RecurrentPlanner(ModelConfig(num_recurrent_steps=3))
    outputs = model(batch)

    assert outputs.policy_logits.shape == (2, batch.legal_move_mask.shape[1])
    assert outputs.step_policy_logits.shape == (3, 2, batch.legal_move_mask.shape[1])
    assert outputs.uncertainty.shape == (2,)
    assert outputs.step_halting_logits.shape == (3, 2)
    assert torch.equal(outputs.policy_logits, outputs.step_policy_logits[-1])
    assert torch.equal(outputs.halting_logits, outputs.step_halting_logits[-1])

    repeated_legal_mask = batch.legal_move_mask.unsqueeze(0).expand_as(outputs.step_policy_logits)
    assert torch.isfinite(outputs.step_policy_logits[repeated_legal_mask]).all()
    assert torch.isneginf(outputs.step_policy_logits[~repeated_legal_mask]).all()
    assert sum(isinstance(module, PlannerStep) for module in model.modules()) == 1
    assert not torch.allclose(outputs.step_policy_logits[0], outputs.step_policy_logits[-1])
    assert not torch.allclose(outputs.step_halting_logits[0], outputs.step_halting_logits[-1])
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/model/test_recurrent.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'neuralchessengine.model.recurrent'`

- [ ] **Step 3: Extend the output heads and add the recurrent wrapper**

```python
from dataclasses import dataclass

import torch
from torch import nn

from neuralchessengine.model.embeddings import SquareTokenEmbedder
from neuralchessengine.model.transformer import TransformerTrunk


@dataclass(frozen=True)
class PlannerOutputs:
    policy_logits: torch.Tensor
    wdl_logits: torch.Tensor
    move_quality_logits: torch.Tensor
    collapse_logits: torch.Tensor
    uncertainty: torch.Tensor
    halting_logits: torch.Tensor


class OutputHeads(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.policy_head = nn.Linear(config.d_model, config.move_vocab_size)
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
        return PlannerOutputs(
            policy_logits=masked_policy,
            wdl_logits=self.wdl_head(pooled),
            move_quality_logits=self.move_quality_head(pooled),
            collapse_logits=self.collapse_head(pooled),
            uncertainty=torch.nn.functional.softplus(self.uncertainty_head(pooled)).squeeze(-1),
            halting_logits=self.halting_head(pooled).squeeze(-1),
        )


class BaselinePlanner(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.embedder = SquareTokenEmbedder(config)
        self.trunk = TransformerTrunk(config)
        self.heads = OutputHeads(config)

    def forward(self, board) -> PlannerOutputs:
        tokens = self.embedder(board)
        encoded = self.trunk(tokens)
        pooled = encoded[:, 0]
        return self.heads(pooled, board.legal_move_mask)
```

```python
from dataclasses import dataclass

import torch
from torch import nn

from neuralchessengine.model.embeddings import SquareTokenEmbedder
from neuralchessengine.model.heads import OutputHeads
from neuralchessengine.model.transformer import TransformerTrunk


@dataclass(frozen=True)
class RecurrentOutputs:
    policy_logits: torch.Tensor
    wdl_logits: torch.Tensor
    move_quality_logits: torch.Tensor
    collapse_logits: torch.Tensor
    uncertainty: torch.Tensor
    halting_logits: torch.Tensor
    step_policy_logits: torch.Tensor
    step_halting_logits: torch.Tensor


class PlannerStep(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.trunk = TransformerTrunk(config)
        self.heads = OutputHeads(config)

    def forward(self, latent, legal_move_mask):
        encoded = self.trunk(latent)
        pooled = encoded[:, 0]
        outputs = self.heads(pooled, legal_move_mask)
        return latent + encoded, outputs


class RecurrentPlanner(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.num_recurrent_steps = config.num_recurrent_steps
        self.embedder = SquareTokenEmbedder(config)
        self.step = PlannerStep(config)

    def forward(self, board) -> RecurrentOutputs:
        latent = self.embedder(board)
        step_outputs = []
        for _ in range(self.num_recurrent_steps):
            latent, outputs = self.step(latent, board.legal_move_mask)
            step_outputs.append(outputs)

        last = step_outputs[-1]
        return RecurrentOutputs(
            policy_logits=last.policy_logits,
            wdl_logits=last.wdl_logits,
            move_quality_logits=last.move_quality_logits,
            collapse_logits=last.collapse_logits,
            uncertainty=last.uncertainty,
            halting_logits=last.halting_logits,
            step_policy_logits=torch.stack([output.policy_logits for output in step_outputs], dim=0),
            step_halting_logits=torch.stack([output.halting_logits for output in step_outputs], dim=0),
        )
```

- [ ] **Step 4: Run the recurrent-planner test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/model/test_recurrent.py -v`

Expected: PASS.

- [ ] **Step 5: Commit if explicitly requested**

```bash
git add src/neuralchessengine/model/heads.py src/neuralchessengine/model/recurrent.py tests/unit/model/test_recurrent.py
git commit -m "feat: add recurrent planning and halting heads"
```

### Task 6: Add Losses And A PyTorch Training Step

**Files:**
- Create: `src/neuralchessengine/training/__init__.py`
- Create: `src/neuralchessengine/training/losses.py`
- Create: `src/neuralchessengine/training/train_step.py`
- Test: `tests/unit/training/test_train_step.py`

- [ ] **Step 1: Write the failing train-step test**

```python
from types import SimpleNamespace

import pytest
import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.training.losses import soft_cross_entropy, total_loss
from neuralchessengine.training.train_step import build_optimizer, train_step


def test_soft_cross_entropy_handles_masked_negative_infinity_logits() -> None:
    logits = torch.tensor([[0.0, float("-inf"), float("-inf")]], dtype=torch.float32)
    targets = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)

    loss = soft_cross_entropy(logits, targets)

    assert torch.isfinite(loss)
    assert torch.allclose(loss, torch.tensor(0.0))


def test_total_loss_equals_sum_of_reported_components() -> None:
    outputs = SimpleNamespace(
        policy_logits=torch.tensor([[2.0, 0.0, float("-inf")]], dtype=torch.float32),
        wdl_logits=torch.tensor([[0.3, -0.2, 0.1]], dtype=torch.float32),
        move_quality_logits=torch.tensor([[0.1, 0.2]], dtype=torch.float32),
        collapse_logits=torch.tensor([[0.5, -0.4]], dtype=torch.float32),
        uncertainty=torch.tensor([0.25], dtype=torch.float32),
        halting_logits=torch.tensor([0.15], dtype=torch.float32),
    )
    batch = SimpleNamespace(
        policy_targets=torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32),
        wdl_targets=torch.tensor([[0.7, 0.2, 0.1]], dtype=torch.float32),
        move_quality_targets=torch.tensor([[0.0, 1.0]], dtype=torch.float32),
        collapse_targets=torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        uncertainty_targets=torch.tensor([0.5], dtype=torch.float32),
        halting_targets=torch.tensor([1.0], dtype=torch.float32),
    )

    loss, metrics = total_loss(outputs, batch)
    component_sum = (
        metrics["policy_loss"]
        + metrics["wdl_loss"]
        + metrics["move_quality_loss"]
        + metrics["collapse_loss"]
        + metrics["uncertainty_loss"]
        + metrics["halting_loss"]
    )

    assert torch.allclose(loss.detach(), component_sum)
    assert torch.allclose(metrics["loss"], component_sum)


def test_train_step_returns_finite_loss_and_updates_model() -> None:
    batch = build_synthetic_trace_batch(batch_size=2)
    model = RecurrentPlanner(ModelConfig())
    optimizer = build_optimizer(model, learning_rate=1e-3)
    before = next(model.parameters()).detach().clone()

    metrics = train_step(model, optimizer, batch, device=torch.device("cpu"))

    after = next(model.parameters()).detach()
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert not torch.equal(before, after)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for this device contract check")
def test_train_step_requires_model_to_be_on_target_device() -> None:
    batch = build_synthetic_trace_batch(batch_size=2)
    model = RecurrentPlanner(ModelConfig())
    optimizer = build_optimizer(model, learning_rate=1e-3)

    with pytest.raises(ValueError, match="train_step expected model parameters on cuda"):
        train_step(model, optimizer, batch, device=torch.device("cuda"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for this execution path")
def test_train_step_runs_on_caller_managed_cuda_device() -> None:
    batch = build_synthetic_trace_batch(batch_size=2)
    device = torch.device("cuda")
    model = RecurrentPlanner(ModelConfig()).to(device)
    optimizer = build_optimizer(model, learning_rate=1e-3)
    before = next(model.parameters()).detach().clone()

    metrics = train_step(model, optimizer, batch, device=device)

    after = next(model.parameters()).detach()
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert not torch.equal(before, after)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/training/test_train_step.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'neuralchessengine.training'`

- [ ] **Step 3: Write the multi-head loss helpers and training step**

```python
import torch
import torch.nn.functional as F


def soft_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    safe_log_probs = log_probs.masked_fill(targets == 0, 0.0)
    return -(targets * safe_log_probs).sum(dim=-1).mean()


def total_loss(outputs, batch):
    policy = soft_cross_entropy(outputs.policy_logits, batch.policy_targets)
    wdl = soft_cross_entropy(outputs.wdl_logits, batch.wdl_targets)
    move_quality = soft_cross_entropy(outputs.move_quality_logits, batch.move_quality_targets)
    collapse = soft_cross_entropy(outputs.collapse_logits, batch.collapse_targets)
    uncertainty = F.mse_loss(outputs.uncertainty, batch.uncertainty_targets)
    halting = F.binary_cross_entropy_with_logits(outputs.halting_logits, batch.halting_targets)
    loss = policy + wdl + move_quality + collapse + uncertainty + halting
    return loss, {
        "loss": loss.detach(),
        "policy_loss": policy.detach(),
        "wdl_loss": wdl.detach(),
        "move_quality_loss": move_quality.detach(),
        "collapse_loss": collapse.detach(),
        "uncertainty_loss": uncertainty.detach(),
        "halting_loss": halting.detach(),
    }
```

```python
import torch

from neuralchessengine.training.losses import total_loss


def build_optimizer(model, learning_rate: float):
    return torch.optim.AdamW(model.parameters(), lr=learning_rate)


def train_step(model, optimizer, batch, device: torch.device):
    model.train()
    first_param = next(model.parameters(), None)
    same_type = first_param is None or first_param.device.type == device.type
    same_index = (
        first_param is None
        or device.index is None
        or first_param.device.index == device.index
    )
    if not (same_type and same_index):
        raise ValueError(
            f"train_step expected model parameters on {device}, found {first_param.device}. "
            "Move the model to the target device before building the optimizer."
        )
    device_batch = batch.to(device)
    optimizer.zero_grad(set_to_none=True)
    outputs = model(device_batch.board)
    loss, metrics = total_loss(outputs, device_batch)
    loss.backward()
    optimizer.step()
    return {name: float(value.cpu()) for name, value in metrics.items()}
```

- [ ] **Step 4: Run the train-step test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/training/test_train_step.py -v`

Expected: PASS.

- [ ] **Step 5: Commit if explicitly requested**

```bash
git add src/neuralchessengine/training/__init__.py src/neuralchessengine/training/losses.py src/neuralchessengine/training/train_step.py tests/unit/training/test_train_step.py
git commit -m "feat: add torch training step"
```

### Task 7: Add The Synthetic Smoke Training And Evaluation Loop

**Files:**
- Create: `src/neuralchessengine/eval/__init__.py`
- Create: `src/neuralchessengine/eval/metrics.py`
- Create: `src/neuralchessengine/training/supervised.py`
- Create: `scripts/run_smoke_train.py`
- Test: `tests/integration/test_smoke_train.py`

- [ ] **Step 1: Write the failing smoke-train integration test**

```python
import math
from types import SimpleNamespace

import torch

from neuralchessengine.eval.metrics import summarize_outputs


def test_smoke_training_runs_one_epoch_on_synthetic_data(monkeypatch) -> None:
    import neuralchessengine.training.supervised as supervised

    real_require_cuda = supervised.require_cuda
    calls = {"count": 0}

    def tracked_require_cuda():
        calls["count"] += 1
        return real_require_cuda()

    monkeypatch.setattr(supervised, "require_cuda", tracked_require_cuda)

    metrics = supervised.run_smoke_train(num_steps=2, batch_size=2)

    assert set(metrics) == {"loss", "policy_top1", "mean_uncertainty", "mean_halting"}
    assert metrics["loss"] > 0.0
    assert 0.0 <= metrics["policy_top1"] <= 1.0
    assert 0.0 <= metrics["mean_halting"] <= 1.0
    assert metrics["mean_uncertainty"] >= 0.0
    assert math.isfinite(metrics["loss"])
    assert math.isfinite(metrics["policy_top1"])
    assert math.isfinite(metrics["mean_uncertainty"])
    assert math.isfinite(metrics["mean_halting"])
    assert calls["count"] == 1


def test_summarize_outputs_returns_expected_summary_values() -> None:
    outputs = SimpleNamespace(
        policy_logits=torch.tensor([[3.0, 1.0, float("-inf")], [0.5, 2.0, float("-inf")]], dtype=torch.float32),
        uncertainty=torch.tensor([0.2, 0.4], dtype=torch.float32),
        halting_logits=torch.tensor([0.0, 0.0], dtype=torch.float32),
    )
    batch = SimpleNamespace(
        policy_targets=torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32)
    )

    summary = summarize_outputs(outputs, batch)

    assert set(summary) == {"policy_top1", "mean_uncertainty", "mean_halting"}
    assert math.isclose(summary["policy_top1"], 0.5, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(summary["mean_uncertainty"], 0.3, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(summary["mean_halting"], 0.5, rel_tol=1e-6, abs_tol=1e-6)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/integration/test_smoke_train.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'neuralchessengine.training.supervised'`

- [ ] **Step 3: Write the metrics helpers, smoke train loop, and script entrypoint**

```python
import torch


def summarize_outputs(outputs, batch):
    predicted = outputs.policy_logits.argmax(dim=-1)
    expected = batch.policy_targets.argmax(dim=-1)
    policy_top1 = (predicted == expected).to(torch.float32).mean()
    mean_uncertainty = outputs.uncertainty.mean()
    mean_halting = outputs.halting_logits.sigmoid().mean()
    return {
        "policy_top1": float(policy_top1.cpu()),
        "mean_uncertainty": float(mean_uncertainty.cpu()),
        "mean_halting": float(mean_halting.cpu()),
    }
```

```python
import torch

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.synthetic import build_synthetic_trace_batch
from neuralchessengine.eval.metrics import summarize_outputs
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.device import require_cuda
from neuralchessengine.training.train_step import build_optimizer, train_step


def run_smoke_train(num_steps: int = 4, batch_size: int = 2):
    device = require_cuda()
    batch = build_synthetic_trace_batch(batch_size=batch_size).to(device)
    model = RecurrentPlanner(ModelConfig()).to(device)
    optimizer = build_optimizer(model, learning_rate=1e-3)

    metrics = {}
    for _ in range(num_steps):
        metrics = train_step(model, optimizer, batch, device=device)

    model.eval()
    with torch.no_grad():
        outputs = model(batch.board)
        summary = summarize_outputs(outputs, batch)

    summary["loss"] = metrics["loss"]
    return summary
```

```python
from neuralchessengine.training.supervised import run_smoke_train


def main() -> None:
    print(run_smoke_train())


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the smoke integration path to verify it passes**

Run: `conda run -n chess python -m pytest tests/integration/test_smoke_train.py -v && conda run -n chess python scripts/run_smoke_train.py`

Expected: PASS and the script prints a metrics dictionary containing `loss` and `policy_top1`.

- [ ] **Step 5: Commit if explicitly requested**

```bash
git add src/neuralchessengine/eval/__init__.py src/neuralchessengine/eval/metrics.py src/neuralchessengine/training/supervised.py scripts/run_smoke_train.py tests/integration/test_smoke_train.py
git commit -m "feat: add smoke training loop"
```

## Exit Criteria For Plan A

- The repository contains `environment.yml`, and `conda env update -n chess -f environment.yml --prune` is the canonical setup path.
- CUDA smoke test passes and fails fast if PyTorch falls back to CPU.
- FEN encoding returns square tokens, eight global features (the last is a FEN-derived en-passant-target flag, not repetition state), and legal-move masks.
- Synthetic trace batches expose policy, WDL, move-quality, collapse, uncertainty, and halting targets.
- Baseline planner emits masked policy logits and distributional value heads.
- Recurrent planner uses a shared `PlannerStep` instance and returns per-step halting traces.
- `train_step()` returns finite metrics and updates model parameters.
- `run_smoke_train()` completes on CUDA from the `chess` conda environment and prints a metrics dictionary.

## Follow-On Planning Boundary

When Plan A is complete, stop and write a new plan for real search-trace ingestion before adding branch generation, micro-planning, distributed training, `torch.compile`, Lightning, or self-play. Do not fold Plans B-D into this implementation pass.
