# History-Aware Repetition Pretraining Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add real last-8-ply history inputs to the shared board representation and train the first history-dependent Stage 1 objective: repetition-count classification from replayed move histories.

**Architecture:** Extend `BoardBatch` and the shared embedder to carry padded move-history tokens plus irreversible flags, route a padding mask through the transformer backbone, and build a small repetition-pretraining path that reuses `RepresentationPretrainer` with a new pooled repetition head. Keep the existing FEN-only pretraining path working unchanged by encoding empty history explicitly instead of inventing repetition features from bare FENs.

**Tech Stack:** Python 3.12 in conda environment `chess`, PyTorch 2.x with CUDA, `python-chess`, `pytest`

---

### Task 1: Add History Replay Utilities And History-Aware Board Encoding

**Files:**
- Create: `src/neuralchessengine/board/history.py`
- Modify: `src/neuralchessengine/board/state.py`
- Modify: `src/neuralchessengine/board/encoding.py`
- Modify: `src/neuralchessengine/board/__init__.py`
- Modify: `src/neuralchessengine/config.py`
- Test: `tests/unit/board/test_history.py`
- Modify: `tests/unit/board/test_encoding.py`

- [ ] **Step 1: Write the failing history replay and encoding tests**

```python
import chess

from neuralchessengine.board.encoding import encode_fens, encode_history_positions
from neuralchessengine.board.history import GameHistory, replay_game_history


def test_replay_game_history_tracks_recent_moves_and_irreversible_flags() -> None:
    game = GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("g1f3", "g8f6", "f3g1", "f6g8", "g1f3"),
    )

    positions = replay_game_history(game, history_len=4)

    assert positions[0].fen == chess.STARTING_FEN
    assert positions[0].recent_moves == ()
    assert positions[-1].recent_moves == ("g8f6", "f3g1", "f6g8", "g1f3")
    assert positions[-1].recent_irreversible == (False, False, False, False)


def test_encode_fens_emits_explicit_empty_history() -> None:
    batch = encode_fens([chess.STARTING_FEN])

    assert batch.history_tokens.shape == (1, 8)
    assert batch.history_mask.shape == (1, 8)
    assert batch.history_irreversible.shape == (1, 8)
    assert not batch.history_mask.any()


def test_encode_history_positions_pads_left_and_marks_valid_slots() -> None:
    game = GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("g1f3", "g8f6", "f3g1"),
    )
    positions = replay_game_history(game, history_len=4)

    batch = encode_history_positions([positions[-1]], history_len=4)

    assert batch.history_mask[0].tolist() == [False, True, True, True]
    assert int(batch.history_tokens[0, -1].item()) > 0
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `conda run -n chess python -m pytest tests/unit/board/test_history.py tests/unit/board/test_encoding.py -v`

Expected: FAIL because history replay utilities, history tensors, and `encode_history_positions()` do not exist yet.

- [ ] **Step 3: Add history replay records and history-aware encoding**

```python
@dataclass(frozen=True)
class GameHistory:
    start_fen: str
    moves: tuple[str, ...]


@dataclass(frozen=True)
class HistoricalPosition:
    fen: str
    recent_moves: tuple[str, ...]
    recent_irreversible: tuple[bool, ...]
```

```python
def replay_game_history(game: GameHistory, history_len: int) -> list[HistoricalPosition]:
    board = chess.Board(game.start_fen)
    positions = [HistoricalPosition(board.fen(), (), ())]
    recent_moves: list[str] = []
    recent_irreversible: list[bool] = []
    for uci in game.moves:
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            raise ValueError(f"illegal replay move {uci} for {board.fen()}")
        recent_moves.append(uci)
        recent_irreversible.append(board.is_irreversible(move))
        board.push(move)
        positions.append(
            HistoricalPosition(
                fen=board.fen(),
                recent_moves=tuple(recent_moves[-history_len:]),
                recent_irreversible=tuple(recent_irreversible[-history_len:]),
            )
        )
    return positions
```

```python
@dataclass(frozen=True)
class BoardBatch:
    square_tokens: torch.Tensor
    global_features: torch.Tensor
    legal_move_mask: torch.Tensor
    history_tokens: torch.Tensor
    history_mask: torch.Tensor
    history_irreversible: torch.Tensor

    def to(self, device: torch.device) -> "BoardBatch":
        return BoardBatch(
            square_tokens=self.square_tokens.to(device),
            global_features=self.global_features.to(device),
            legal_move_mask=self.legal_move_mask.to(device),
            history_tokens=self.history_tokens.to(device),
            history_mask=self.history_mask.to(device),
            history_irreversible=self.history_irreversible.to(device),
        )

    def padding_mask(self) -> torch.Tensor:
        base = torch.zeros(
            (self.square_tokens.shape[0], 1 + self.square_tokens.shape[1]),
            dtype=torch.bool,
            device=self.square_tokens.device,
        )
        return torch.cat([base, ~self.history_mask], dim=1)
```

```python
HISTORY_PAD_TOKEN = 0


def encode_fens(fens: list[str], history_len: int = 8) -> BoardBatch:
    boards = [chess.Board(fen) for fen in fens]
    square_tokens = np.stack([_encode_square_tokens(board) for board in boards], axis=0)
    global_features = np.stack([_encode_global_features(board) for board in boards], axis=0)
    masks = np.stack([legal_move_mask(board) for board in boards], axis=0)
    batch_size = len(fens)
    return BoardBatch(
        square_tokens=torch.from_numpy(square_tokens),
        global_features=torch.from_numpy(global_features),
        legal_move_mask=torch.from_numpy(masks),
        history_tokens=torch.zeros((batch_size, history_len), dtype=torch.long),
        history_mask=torch.zeros((batch_size, history_len), dtype=torch.bool),
        history_irreversible=torch.zeros((batch_size, history_len), dtype=torch.bool),
    )
```

```python
def encode_history_positions(positions: list[HistoricalPosition], history_len: int = 8) -> BoardBatch:
    encoded = encode_fens([position.fen for position in positions], history_len=history_len)
    history_tokens = torch.zeros((len(positions), history_len), dtype=torch.long)
    history_mask = torch.zeros((len(positions), history_len), dtype=torch.bool)
    history_irreversible = torch.zeros((len(positions), history_len), dtype=torch.bool)
    for row_idx, position in enumerate(positions):
        start = history_len - len(position.recent_moves)
        for offset, uci in enumerate(position.recent_moves, start=start):
            history_tokens[row_idx, offset] = move_to_index(uci) + 1
            history_mask[row_idx, offset] = True
            history_irreversible[row_idx, offset] = position.recent_irreversible[offset - start]
    return BoardBatch(
        square_tokens=encoded.square_tokens,
        global_features=encoded.global_features,
        legal_move_mask=encoded.legal_move_mask,
        history_tokens=history_tokens,
        history_mask=history_mask,
        history_irreversible=history_irreversible,
    )
```

```python
@dataclass(frozen=True)
class ModelConfig:
    move_vocab_size: int = len(MOVE_VOCAB)
    history_len: int = 8
    history_vocab_size: int = len(MOVE_VOCAB) + 1
    seq_len: int = 73
```

- [ ] **Step 4: Run the history tests to verify they pass**

Run: `conda run -n chess python -m pytest tests/unit/board/test_history.py tests/unit/board/test_encoding.py -v`

Expected: PASS.

- [ ] **Step 5: Commit the history-encoding foundation**

Run: `git add src/neuralchessengine/board/history.py src/neuralchessengine/board/state.py src/neuralchessengine/board/encoding.py src/neuralchessengine/board/__init__.py src/neuralchessengine/config.py tests/unit/board/test_history.py tests/unit/board/test_encoding.py && git commit -m "feat: add history-aware board encoding"`

Expected: the commit succeeds with the new replay and encoding files staged.

### Task 2: Thread History Masks Through The Shared Backbone

**Files:**
- Modify: `src/neuralchessengine/model/embeddings.py`
- Modify: `src/neuralchessengine/model/transformer.py`
- Modify: `src/neuralchessengine/model/heads.py`
- Modify: `src/neuralchessengine/model/recurrent.py`
- Modify: `src/neuralchessengine/pretrain/model.py`
- Test: `tests/unit/model/test_history_embeddings.py`
- Modify: `tests/unit/pretrain/test_model.py`

- [ ] **Step 1: Write the failing history-aware forward tests**

```python
import chess

from neuralchessengine.board.encoding import encode_history_positions
from neuralchessengine.board.history import GameHistory, replay_game_history
from neuralchessengine.config import ModelConfig
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.pretrain.model import RepresentationPretrainer


def test_recurrent_planner_accepts_history_aware_board_batches() -> None:
    game = GameHistory(start_fen=chess.STARTING_FEN, moves=("g1f3", "g8f6", "f3g1"))
    positions = replay_game_history(game, history_len=8)
    board = encode_history_positions(positions[1:], history_len=8)
    model = RecurrentPlanner(ModelConfig())

    outputs = model(board)

    assert outputs.policy_logits.shape[0] == len(positions) - 1


def test_representation_pretrainer_uses_extended_sequence_length() -> None:
    game = GameHistory(start_fen=chess.STARTING_FEN, moves=("g1f3", "g8f6"))
    board = encode_history_positions(replay_game_history(game, history_len=8), history_len=8)
    model = RepresentationPretrainer(ModelConfig())

    outputs = model(board)

    assert outputs.masked_square_logits.shape[1] == 64
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `conda run -n chess python -m pytest tests/unit/model/test_history_embeddings.py tests/unit/pretrain/test_model.py -v`

Expected: FAIL because the embedder and transformer trunk do not yet understand history tensors or padding masks.

- [ ] **Step 3: Add history embeddings and transformer padding-mask support**

```python
class SquareTokenEmbedder(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.square_embed = nn.Embedding(14, config.d_model)
        self.global_proj = nn.Linear(config.global_feature_dim, config.d_model)
        self.history_embed = nn.Embedding(config.history_vocab_size, config.d_model, padding_idx=0)
        self.irreversible_embed = nn.Embedding(2, config.d_model)
        self.position_embed = nn.Embedding(config.seq_len, config.d_model)

    def forward(self, board) -> torch.Tensor:
        square_emb = self.square_embed(board.square_tokens)
        global_token = self.global_proj(board.global_features).unsqueeze(1)
        history_emb = self.history_embed(board.history_tokens)
        history_emb = history_emb + self.irreversible_embed(board.history_irreversible.long())
        history_emb = history_emb * board.history_mask.unsqueeze(-1)
        tokens = torch.cat([global_token, square_emb, history_emb], dim=1)
        positions = torch.arange(tokens.shape[1], device=tokens.device, dtype=torch.long).unsqueeze(0).expand(tokens.shape[0], -1)
        return tokens + self.position_embed(positions)
```

```python
class TransformerTrunk(nn.Module):
    def forward(self, tokens, padding_mask=None):
        return self.norm(self.encoder(tokens, src_key_padding_mask=padding_mask))
```

```python
class PlannerStep(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.trunk = TransformerTrunk(config)
        self.heads = OutputHeads(config)

    def forward(self, latent: torch.Tensor, legal_move_mask: torch.Tensor, padding_mask: torch.Tensor):
        encoded = self.trunk(latent, padding_mask=padding_mask)
        pooled = encoded[:, 0]
        outputs = self.heads(pooled, legal_move_mask)
        return latent + encoded, outputs
```

```python
class RecurrentPlanner(nn.Module):
    def forward(self, board) -> RecurrentOutputs:
        latent = self.embedder(board)
        padding_mask = board.padding_mask()
        step_outputs = []
        for _ in range(self.num_recurrent_steps):
            latent, outputs = self.step(latent, board.legal_move_mask, padding_mask)
            step_outputs.append(outputs)
        last = step_outputs[-1]
        return RecurrentOutputs(
            policy_logits=last.policy_logits,
            rank_stability_logits=last.rank_stability_logits,
            improvement_logits=last.improvement_logits,
            branch_move_logits=last.branch_move_logits,
            branch_reply_logits=last.branch_reply_logits,
            branch_hazard_logits=last.branch_hazard_logits,
            branch_wdl_logits=last.branch_wdl_logits,
            branch_uncertainty=last.branch_uncertainty,
            wdl_logits=last.wdl_logits,
            mate_distance_logits=last.mate_distance_logits,
            conversion_logits=last.conversion_logits,
            move_quality_logits=last.move_quality_logits,
            collapse_logits=last.collapse_logits,
            uncertainty=last.uncertainty,
            halting_logits=last.halting_logits,
            step_policy_logits=torch.stack([output.policy_logits for output in step_outputs], dim=0),
            step_rank_stability_logits=torch.stack([output.rank_stability_logits for output in step_outputs], dim=0),
            step_improvement_logits=torch.stack([output.improvement_logits for output in step_outputs], dim=0),
            step_halting_logits=torch.stack([output.halting_logits for output in step_outputs], dim=0),
        )
```

```python
class BaselinePlanner(nn.Module):
    def forward(self, board) -> PlannerOutputs:
        tokens = self.embedder(board)
        encoded = self.trunk(tokens, padding_mask=board.padding_mask())
        pooled = encoded[:, 0]
        return self.heads(pooled, board.legal_move_mask)
```

```python
class RepresentationPretrainer(nn.Module):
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
        )
```

- [ ] **Step 4: Run the history-aware forward tests to verify they pass**

Run: `conda run -n chess python -m pytest tests/unit/model/test_history_embeddings.py tests/unit/pretrain/test_model.py -v`

Expected: PASS.

- [ ] **Step 5: Commit the backbone mask plumbing**

Run: `git add src/neuralchessengine/model/embeddings.py src/neuralchessengine/model/transformer.py src/neuralchessengine/model/heads.py src/neuralchessengine/model/recurrent.py src/neuralchessengine/pretrain/model.py tests/unit/model/test_history_embeddings.py tests/unit/pretrain/test_model.py && git commit -m "feat: thread history masks through backbone"`

Expected: the commit succeeds with the embedder, transformer, and forward-path updates staged.

### Task 3: Add Repetition Targets, Batch Builder, And Head

**Files:**
- Create: `src/neuralchessengine/pretrain/repetition.py`
- Modify: `src/neuralchessengine/pretrain/model.py`
- Modify: `src/neuralchessengine/pretrain/__init__.py`
- Test: `tests/unit/pretrain/test_repetition_data.py`
- Test: `tests/unit/pretrain/test_repetition_model.py`

- [ ] **Step 1: Write the failing repetition data and model tests**

```python
import chess

from neuralchessengine.board.history import GameHistory
from neuralchessengine.config import ModelConfig
from neuralchessengine.pretrain.model import RepresentationPretrainer
from neuralchessengine.pretrain.repetition import build_repetition_pretrain_batch


def test_build_repetition_pretrain_batch_derives_repetition_classes_from_replay() -> None:
    game = GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"),
    )

    batch = build_repetition_pretrain_batch([game], history_len=8)

    assert batch.repetition_targets.tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 2]


def test_representation_pretrainer_emits_repetition_logits() -> None:
    game = GameHistory(start_fen=chess.STARTING_FEN, moves=("g1f3", "g8f6", "f3g1", "f6g8"))
    batch = build_repetition_pretrain_batch([game], history_len=8)
    model = RepresentationPretrainer(ModelConfig())

    outputs = model(batch.board)

    assert outputs.repetition_logits.shape == (len(batch.repetition_targets), 3)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_repetition_data.py tests/unit/pretrain/test_repetition_model.py -v`

Expected: FAIL because the repetition batch builder and repetition head do not exist yet.

- [ ] **Step 3: Add repetition target derivation and the pooled repetition head**

```python
@dataclass(frozen=True)
class RepetitionPretrainBatch:
    board: BoardBatch
    repetition_targets: torch.Tensor

    def to(self, device: torch.device) -> "RepetitionPretrainBatch":
        return RepetitionPretrainBatch(
            board=self.board.to(device),
            repetition_targets=self.repetition_targets.to(device),
        )
```

```python
def _repetition_target(board: chess.Board) -> int:
    if board.is_repetition(3):
        return 2
    if board.is_repetition(2):
        return 1
    return 0


def build_repetition_pretrain_batch(
    games: list[GameHistory],
    history_len: int = 8,
) -> RepetitionPretrainBatch:
    positions = []
    targets = []
    for game in games:
        replayed = replay_game_history(game, history_len=history_len)
        board = chess.Board(game.start_fen)
        positions.append(replayed[0])
        targets.append(_repetition_target(board))
        for uci, position in zip(game.moves, replayed[1:]):
            board.push_uci(uci)
            positions.append(position)
            targets.append(_repetition_target(board))
    return RepetitionPretrainBatch(
        board=encode_history_positions(positions, history_len=history_len),
        repetition_targets=torch.tensor(targets, dtype=torch.long),
    )
```

```python
@dataclass(frozen=True)
class PretrainOutputs:
    masked_square_logits: torch.Tensor
    legal_move_logits: torch.Tensor
    attack_map_logits: torch.Tensor
    material_summary_logits: torch.Tensor
    king_safety_logits: torch.Tensor
    repetition_logits: torch.Tensor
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
        )
```

- [ ] **Step 4: Run the repetition data and model tests to verify they pass**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_repetition_data.py tests/unit/pretrain/test_repetition_model.py -v`

Expected: PASS.

- [ ] **Step 5: Commit the repetition batch and head**

Run: `git add src/neuralchessengine/pretrain/repetition.py src/neuralchessengine/pretrain/model.py src/neuralchessengine/pretrain/__init__.py tests/unit/pretrain/test_repetition_data.py tests/unit/pretrain/test_repetition_model.py && git commit -m "feat: add repetition pretraining targets"`

Expected: the commit succeeds with the repetition builder and head staged.

### Task 4: Add Repetition Loss, Training Step, And CUDA Smoke Verification

**Files:**
- Modify: `src/neuralchessengine/pretrain/__init__.py`
- Create: `src/neuralchessengine/training/repetition_pretrain.py`
- Create: `scripts/run_repetition_pretrain_smoke.py`
- Test: `tests/unit/pretrain/test_repetition_loss.py`
- Test: `tests/integration/test_repetition_pretrain_smoke.py`

- [ ] **Step 1: Write the failing repetition loss and smoke tests**

```python
import math
from types import SimpleNamespace

import torch

from neuralchessengine.training.repetition_pretrain import repetition_pretrain_loss


def test_repetition_pretrain_loss_reports_repetition_component() -> None:
    outputs = SimpleNamespace(repetition_logits=torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float32))
    batch = SimpleNamespace(repetition_targets=torch.tensor([2], dtype=torch.long))

    _, metrics = repetition_pretrain_loss(outputs, batch)

    assert "loss" in metrics
    assert "repetition_loss" in metrics


def test_repetition_pretrain_smoke_training_runs_on_cuda_fixture() -> None:
    from neuralchessengine.training.repetition_pretrain import run_repetition_pretrain_smoke

    metrics = run_repetition_pretrain_smoke(num_steps=2)

    assert math.isfinite(metrics["loss"])
    assert math.isfinite(metrics["repetition_loss"])
    assert metrics["repetition_loss"] > 0.0
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `conda run -n chess python -m pytest tests/unit/pretrain/test_repetition_loss.py tests/integration/test_repetition_pretrain_smoke.py -v`

Expected: FAIL because the repetition loss and smoke-training path do not exist yet.

- [ ] **Step 3: Add the repetition loss, train step, and smoke runner**

```python
def repetition_pretrain_loss(outputs, batch):
    repetition = F.cross_entropy(outputs.repetition_logits, batch.repetition_targets)
    return repetition, {
        "loss": repetition.detach(),
        "repetition_loss": repetition.detach(),
    }
```

```python
def repetition_pretrain_step(model, optimizer, batch, device: torch.device):
    model.train()
    first_param = next(model.parameters(), None)
    same_type = first_param is None or first_param.device.type == device.type
    same_index = first_param is None or device.index is None or first_param.device.index == device.index
    if not (same_type and same_index):
        raise ValueError(
            f"repetition_pretrain_step expected model parameters on {device}, found {first_param.device}. "
            "Move the model to the target device before building the optimizer."
        )
    device_batch = batch.to(device)
    optimizer.zero_grad(set_to_none=True)
    outputs = model(device_batch.board)
    loss, metrics = repetition_pretrain_loss(outputs, device_batch)
    loss.backward()
    optimizer.step()
    return {name: float(value.cpu()) for name, value in metrics.items()}
```

```python
_REPETITION_GAMES = [
    GameHistory(
        start_fen=chess.STARTING_FEN,
        moves=("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"),
    ),
]


def run_repetition_pretrain_smoke(num_steps: int = 4):
    device = require_cuda()
    batch = build_repetition_pretrain_batch(_REPETITION_GAMES, history_len=ModelConfig().history_len).to(device)
    model = RepresentationPretrainer(ModelConfig()).to(device)
    optimizer = build_optimizer(model, learning_rate=1e-3)
    metrics = {}
    for _ in range(num_steps):
        metrics = repetition_pretrain_step(model, optimizer, batch, device=device)
    return metrics
```

```python
from neuralchessengine.training.repetition_pretrain import run_repetition_pretrain_smoke


def main() -> None:
    print(run_repetition_pretrain_smoke())


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the final verification commands**

Run: `conda run -n chess python -m pytest tests/unit/board/test_history.py tests/unit/model/test_history_embeddings.py tests/unit/pretrain/test_repetition_data.py tests/unit/pretrain/test_repetition_model.py tests/unit/pretrain/test_repetition_loss.py tests/integration/test_repetition_pretrain_smoke.py -v && conda run -n chess python -m pytest tests/unit/pretrain/test_data.py tests/unit/pretrain/test_model.py tests/integration/test_pretrain_smoke.py -v && conda run -n chess python -m pytest tests/ -q && conda run -n chess python scripts/run_repetition_pretrain_smoke.py && conda run -n chess python scripts/run_pretrain_smoke.py`

Expected: PASS, the new repetition-pretraining smoke script reports `repetition_loss`, and the existing FEN-only pretraining path still passes unchanged.

- [ ] **Step 5: Commit the repetition training path**

Run: `git add src/neuralchessengine/pretrain/__init__.py src/neuralchessengine/training/repetition_pretrain.py scripts/run_repetition_pretrain_smoke.py tests/unit/pretrain/test_repetition_loss.py tests/integration/test_repetition_pretrain_smoke.py && git commit -m "feat: add repetition pretraining smoke loop"`

Expected: the commit succeeds with the loss and smoke-path changes staged.
