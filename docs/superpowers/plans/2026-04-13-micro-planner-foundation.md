# Micro-Planner Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a tiny external micro-planner that expands a few predicted branch moves, re-evaluates the resulting child positions, and returns structured feedback for research and debugging.

**Architecture:** Build a small `search` package around the current branch-generator outputs. The micro-planner will decode distinct branch moves from `branch_move_logits`, apply them legally to root FENs, run the same recurrent planner on the child positions, and return child feedback tensors such as WDL and uncertainty. This stays strictly shallow: no tree search, no self-play, and no branch-memory architecture yet.

**Tech Stack:** Python 3.12 in conda environment `chess`, PyTorch 2.x with CUDA, `python-chess`, `pytest`

**Command Convention:** Every Python command in this plan must run inside the `chess` environment. Prefer `conda run -n chess ...` so the environment requirement stays explicit and reproducible.

---

### Task 1: Add Move Decoding And Child Expansion Helpers

**Files:**
- Modify: `src/neuralchessengine/board/move_vocab.py`
- Create: `src/neuralchessengine/search/__init__.py`
- Create: `src/neuralchessengine/search/micro_planner.py`
- Test: `tests/unit/search/test_micro_planner.py`

- [ ] **Step 1: Write the failing branch-selection and child-expansion test**

```python
import chess
import torch

from neuralchessengine.board.move_vocab import MOVE_VOCAB, move_to_index
from neuralchessengine.search.micro_planner import expand_micro_plan_children, select_branch_moves


def test_select_branch_moves_chooses_distinct_legal_moves_and_expands_children() -> None:
    fens = [
        chess.STARTING_FEN,
        "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
    ]
    branch_move_logits = torch.full((2, 2, len(MOVE_VOCAB)), float("-inf"))
    branch_move_logits[0, 0, move_to_index("e2e4")] = 5.0
    branch_move_logits[0, 1, move_to_index("e2e4")] = 4.0
    branch_move_logits[0, 1, move_to_index("d2d4")] = 3.5
    branch_move_logits[1, 0, move_to_index("g2g3")] = 4.0
    branch_move_logits[1, 1, move_to_index("f2f3")] = 3.0

    selected_moves = select_branch_moves(fens, branch_move_logits)
    child_fens = expand_micro_plan_children(fens, selected_moves)

    assert selected_moves == (("e2e4", "d2d4"), ("g2g3", "f2f3"))
    assert chess.Board(child_fens[0][0]).piece_at(chess.E4).symbol() == "P"
    assert chess.Board(child_fens[1][0]).piece_at(chess.G3).symbol() == "P"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/search/test_micro_planner.py -v`

Expected: FAIL because `neuralchessengine.search.micro_planner` does not exist yet.

- [ ] **Step 3: Add move decoding and child expansion helpers**

```python
def index_to_move(index: int) -> str:
    return MOVE_VOCAB[index]
```

```python
from dataclasses import dataclass

import chess
import torch

from neuralchessengine.board.move_vocab import index_to_move


def select_branch_moves(
    fens: list[str],
    branch_move_logits: torch.Tensor,
) -> tuple[tuple[str, ...], ...]:
    logits_cpu = branch_move_logits.detach().cpu()
    if len(fens) != logits_cpu.shape[0]:
        raise ValueError("fens and branch_move_logits batch size must match")
    selections = []
    for fen, row_logits in zip(fens, logits_cpu):
        board = chess.Board(fen)
        legal_moves = {move.uci() for move in board.legal_moves}
        if len(legal_moves) < row_logits.shape[0]:
            raise ValueError(f"micro planner requires at least {row_logits.shape[0]} distinct legal moves for {fen}")
        used_moves: set[str] = set()
        row_selection = []
        for slot_logits in row_logits:
            candidate_indices = torch.argsort(slot_logits, descending=True)
            chosen_move = None
            for candidate_idx in candidate_indices.tolist():
                move = index_to_move(candidate_idx)
                if move in legal_moves and move not in used_moves:
                    chosen_move = move
                    break
            if chosen_move is None:
                raise ValueError(f"could not decode a distinct legal branch move for {fen}")
            used_moves.add(chosen_move)
            row_selection.append(chosen_move)
        selections.append(tuple(row_selection))
    return tuple(selections)


def expand_micro_plan_children(
    fens: list[str],
    selected_moves: tuple[tuple[str, ...], ...],
) -> tuple[tuple[str, ...], ...]:
    child_rows = []
    for fen, row_moves in zip(fens, selected_moves):
        board = chess.Board(fen)
        children = []
        for move_uci in row_moves:
            child = board.copy(stack=False)
            child.push(chess.Move.from_uci(move_uci))
            children.append(child.fen())
        child_rows.append(tuple(children))
    return tuple(child_rows)
```

- [ ] **Step 4: Run the child-expansion test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/search/test_micro_planner.py -v`

Expected: PASS.

### Task 2: Run The Model On Child Positions And Return Structured Feedback

**Files:**
- Modify: `src/neuralchessengine/search/micro_planner.py`
- Test: `tests/unit/search/test_micro_planner.py`

- [ ] **Step 1: Write the failing micro-planner feedback test**

```python
from pathlib import Path

import chess

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.search.micro_planner import run_micro_planner


def test_run_micro_planner_returns_legal_child_feedback_shapes() -> None:
    records = load_search_trace_records(Path("tests/fixtures/search_traces/sample_trace.jsonl"))
    fens = [record.fen for record in records]
    model = RecurrentPlanner(ModelConfig(num_recurrent_steps=3, num_branches=2))

    result = run_micro_planner(model, fens)

    assert len(result.selected_moves) == 2
    assert result.child_wdl_logits.shape == (2, 2, 3)
    assert result.child_uncertainty.shape == (2, 2)
    for fen, row_moves in zip(fens, result.selected_moves):
        legal_moves = {move.uci() for move in chess.Board(fen).legal_moves}
        assert set(row_moves).issubset(legal_moves)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/unit/search/test_micro_planner.py -v`

Expected: FAIL because `run_micro_planner` does not yet exist.

- [ ] **Step 3: Add the micro-planner result type and child-evaluation loop**

```python
from dataclasses import dataclass

import torch

from neuralchessengine.board.encoding import encode_fens


@dataclass(frozen=True)
class MicroPlanResult:
    selected_moves: tuple[tuple[str, ...], ...]
    child_fens: tuple[tuple[str, ...], ...]
    child_wdl_logits: torch.Tensor
    child_uncertainty: torch.Tensor


def run_micro_planner(
    model,
    fens: list[str],
    num_branches: int | None = None,
) -> MicroPlanResult:
    branch_count = num_branches or model.step.heads.num_branches
    if branch_count < 1:
        raise ValueError("run_micro_planner requires num_branches >= 1")
    if branch_count > model.step.heads.num_branches:
        raise ValueError(
            f"run_micro_planner requested {branch_count} branches, "
            f"but the model only exposes {model.step.heads.num_branches}"
        )
    if not fens:
        raise ValueError("run_micro_planner requires at least one root FEN")
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            root_batch = encode_fens(fens).to(device)
            root_outputs = model(root_batch)
            selected_moves = select_branch_moves(fens, root_outputs.branch_move_logits[:, :branch_count, :])
            child_fens = expand_micro_plan_children(fens, selected_moves)
            flat_child_fens = [fen for row in child_fens for fen in row]
            child_batch = encode_fens(flat_child_fens).to(device)
            child_outputs = model(child_batch)
        batch_size = len(fens)
        return MicroPlanResult(
            selected_moves=selected_moves,
            child_fens=child_fens,
            child_wdl_logits=child_outputs.wdl_logits.view(batch_size, branch_count, -1).cpu(),
            child_uncertainty=child_outputs.uncertainty.view(batch_size, branch_count).cpu(),
        )
    finally:
        if was_training:
            model.train()
```

- [ ] **Step 4: Run the micro-planner feedback test to verify it passes**

Run: `conda run -n chess python -m pytest tests/unit/search/test_micro_planner.py -v`

Expected: PASS.

### Task 3: Add A CUDA Trace Micro-Planning Script And Integration Test

**Files:**
- Modify: `src/neuralchessengine/search/micro_planner.py`
- Create: `scripts/run_trace_micro_plan.py`
- Test: `tests/integration/test_trace_micro_plan.py`

- [ ] **Step 1: Write the failing integration test**

```python
def test_trace_micro_plan_runs_on_fixture() -> None:
    from neuralchessengine.search.micro_planner import run_trace_micro_plan

    summary = run_trace_micro_plan(num_branches=2)

    assert summary["num_positions"] == 2
    assert summary["num_branches"] == 2
    assert len(summary["selected_moves"]) == 2
    assert len(summary["selected_moves"][0]) == 2
    assert summary["mean_child_uncertainty"] > 0.0
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `conda run -n chess python -m pytest tests/integration/test_trace_micro_plan.py -v`

Expected: FAIL because `run_trace_micro_plan` and `scripts/run_trace_micro_plan.py` do not yet exist.

- [ ] **Step 3: Add the trace-driven script entrypoint**

```python
from pathlib import Path

from neuralchessengine.config import ModelConfig
from neuralchessengine.data.search_trace import load_search_trace_records
from neuralchessengine.model.recurrent import RecurrentPlanner
from neuralchessengine.runtime.device import require_cuda


def run_trace_micro_plan(
    trace_path: str = "tests/fixtures/search_traces/sample_trace.jsonl",
    num_branches: int = 2,
):
    device = require_cuda()
    records = load_search_trace_records(Path(trace_path))
    fens = [record.fen for record in records]
    model = RecurrentPlanner(ModelConfig(num_recurrent_steps=len(records[0].snapshots), num_branches=num_branches)).to(device)
    result = run_micro_planner(model, fens, num_branches=num_branches)
    return {
        "num_positions": len(fens),
        "num_branches": num_branches,
        "selected_moves": result.selected_moves,
        "mean_child_uncertainty": float(result.child_uncertainty.mean().item()),
    }
```

```python
from neuralchessengine.search.micro_planner import run_trace_micro_plan


def main() -> None:
    print(run_trace_micro_plan())


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the final verification commands**

Run: `conda run -n chess python -m pytest tests/unit/search/test_micro_planner.py tests/integration/test_trace_micro_plan.py -v && conda run -n chess python -m pytest tests/ -v && conda run -n chess python scripts/run_trace_micro_plan.py`

Expected: PASS, the full suite remains green, and the script prints a summary dictionary containing `selected_moves` and `mean_child_uncertainty`.
