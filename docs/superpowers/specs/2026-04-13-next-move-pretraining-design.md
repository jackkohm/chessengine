# Next-Move Pretraining Design

**Scope source:** `program.md` Stage 1 next-move prediction from human and engine games

**Standing assumption:** The user already asked for continuous execution against `program.md`, so this design treats `program.md` as the approved high-level spec and narrows the next Stage 1 follow-on into one implementable slice.

## Goal

Add the first game-imitation objective on top of the new history-aware encoder by training the shared pretraining backbone to predict the next recorded move from replayed game sequences.

This slice will cover:

- per-position next-move targets derived from `GameHistory` replays
- a pooled next-move head on `RepresentationPretrainer`
- a dedicated next-move loss and CUDA smoke-training loop

It will not yet include PGN ingestion at scale, source weighting between human and engine games, joint multi-task sequence batches, or side-to-move consequence targets. Those remain later Stage 1 follow-ons.

## Approaches

### Option 1: Add A Dedicated Next-Move Pretraining Path On The Existing History Backbone

Reuse `GameHistory`, `replay_game_history()`, and `encode_history_positions()` to build one training example for each non-terminal game position, with the recorded next UCI move as the categorical target.

Pros:
- directly uses the history-aware representation we just added
- keeps the change surface narrow and easy to verify
- aligns with `program.md`'s Stage 1 next-move CE objective

Cons:
- creates a second dedicated game-sequence pretraining path beside repetition
- does not yet model data-source provenance

### Option 2: Refactor Repetition And Next-Move Into A Shared Multi-Task Sequence Batch First

Generalize the new repetition builder into a shared game-sequence batch schema that carries multiple sequence-derived targets at once, then add next-move prediction on top.

Pros:
- cleaner long-term consolidation point for later Stage 1 sequence tasks
- reduces duplicate replay-to-batch plumbing

Cons:
- larger refactor right after the repetition slice
- increases regression risk in already-working repetition code
- over-scopes what should be a focused next feature

### Option 3: Defer Stage 1 Next-Move Work And Fold It Into Later Supervised Distillation

Skip a dedicated pretraining head and treat recorded next moves as just another policy target in the later supervised policy/value stage.

Pros:
- no new pretraining module changes
- reuses existing move-vocabulary infrastructure

Cons:
- breaks the staged curriculum in `program.md`
- loses the benefit of early sequence grounding before planner distillation
- delays leverage from the new history-aware encoder

## Recommendation

Choose **Option 1**.

The repo now has the core missing prerequisite: explicit move-history tokens. A focused next-move objective is the smallest slice that turns that new representation into a useful Stage 1 learning signal without forcing a premature multi-task refactor.

## Architecture

### Data

Add a `NextMovePretrainBatch` that contains:

- `board`: history-aware `BoardBatch` for each non-terminal replayed position
- `next_move_targets`: integer move-vocabulary indices for the recorded next move

Build it from `GameHistory` records by:

1. replaying each game with `replay_game_history()`
2. taking every position except the final terminal position
3. aligning each position with the corresponding next UCI move from the original move list
4. encoding the positions with `encode_history_positions()`

This keeps the new target derivation grounded in real replay state instead of re-encoding from bare FENs.

### Model

Extend `RepresentationPretrainer` with a pooled `next_move_head` producing `(batch, move_vocab_size)` logits.

The new head should live alongside:

- `legal_move_head`
- `material_summary_head`
- `king_safety_head`
- `repetition_head`

It uses the same pooled trunk token as the other board-level categorical objectives.

### Losses And Training

Add a dedicated next-move pretraining loss path:

- cross-entropy between `next_move_logits` and `next_move_targets`

Keep this separate from the existing FEN-only pretraining loss and the repetition-specific loss, just as the repetition slice did. That preserves clean task boundaries while the Stage 1 sequence objective mix is still evolving.

Add a CUDA smoke loop using a tiny deterministic set of `GameHistory` fixtures so the new path can be verified independently.

### Scope Boundary

This slice should stop after:

- next-move targets can be built from replayed `GameHistory` positions
- the pretrainer emits next-move logits
- a dedicated next-move training path runs on CUDA and reports finite metrics

It should not yet:

- parse PGN files
- ingest large human or engine corpora
- weight data sources differently
- combine next-move and repetition into one shared multi-task loss
- add sequence-level label smoothing or teacher policies

Those can come after the repo has more than one stable sequence objective.

## Error Handling

Fail fast when:

- the game list is empty
- a game has zero moves, so there is no next-move target
- replay and target counts do not align
- any recorded move is not present in the move vocabulary

The batch builder should only emit positions that actually have a recorded next move.

## Testing Notes

The main regression risks are:

- off-by-one alignment between replayed positions and next-move targets
- accidentally including the terminal position with no target
- predicting UCI indices against the wrong move-vocabulary mapping
- breaking existing repetition or FEN-only pretraining outputs while adding the new head

Tests should pin these directly:

- a golden next-move target sequence from a known `GameHistory`
- model-output shape coverage for `next_move_logits`
- loss metric reporting for the next-move objective
- a CUDA smoke test for the dedicated training path
