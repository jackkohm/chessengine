# State Summary Pretraining Design

**Scope source:** `program.md` Stage 1 representation pretraining

**Standing assumption:** The user asked for continuous execution against `program.md`, so this design narrows another Stage 1 gap into one bounded slice without waiting for a fresh approval turn.

## Goal

Extend the current Stage 1 pretraining path with two more board-summary objectives from `program.md`:

- material summary prediction
- king-safety summary prediction

This slice builds on the existing masked-square / legal-move / attack-map pretrainer instead of starting a new pretraining module.

## Approaches

### Option 1: Add Categorical Summary Heads To The Existing Pretrainer

Keep the current pretraining data path and add two more auxiliary targets:

- categorical piece-count summaries for both sides
- categorical king-zone pressure summaries for both sides

Pros:
- directly reuses the current pretraining infrastructure
- keeps Stage 1 grounded in derivable board-state attributes
- fits the `program.md` preference for categorical game-state objectives

Cons:
- requires choosing compact summary encodings instead of exact full-board reconstruction for these attributes

### Option 2: Add Regression Heads For Raw Material And Safety Scores

Pros:
- simpler targets and smaller heads

Cons:
- conflicts with the stated preference for categorical objectives in Stage 1
- less robust to coarse summary uncertainty

### Option 3: Wait For Game-History Data And Skip To Next-Move Prediction

Pros:
- closer to one of the remaining `program.md` Stage 1 tasks

Cons:
- current repo does not yet have a game-corpus ingestion path
- slows down useful Stage 1 progress that can already be made from board state alone

## Recommendation

Choose **Option 1**.

It makes the current pretrainer more useful immediately, stays faithful to the categorical-objective direction in `program.md`, and avoids pretending the repo already has game-history infrastructure it does not have yet.

## Architecture

### Data

Extend `PretrainBatch` with:

- `material_summary_targets`: integer categories shaped `(batch, 10)`
- `king_safety_targets`: integer categories shaped `(batch, 2)`

`material_summary_targets` will encode piece counts for:

- White: pawns, knights, bishops, rooks, queens
- Black: pawns, knights, bishops, rooks, queens

Each count will be clipped into `0..8`, giving 9 categorical bins.

`king_safety_targets` will encode enemy pressure in each king zone:

- White king zone pressure bucket
- Black king zone pressure bucket

For each side, define the king zone as the king square plus adjacent squares. Count how many of those squares are attacked by the opponent and clip that count into 5 bins: `0, 1, 2, 3, 4+`.

### Model

Extend `RepresentationPretrainer` with:

- `material_summary_head` producing `(batch, 10, 9)` logits
- `king_safety_head` producing `(batch, 2, 5)` logits

These stay as pooled board-summary heads, unlike masked-square and attack-map heads which remain square-local.

### Losses

Extend `pretrain_loss()` with:

- average cross-entropy across the 10 material summary categories
- average cross-entropy across the 2 king-safety categories

The total loss becomes:

- masked square reconstruction
- legal move prediction
- attack map prediction
- material summary prediction
- king-safety summary prediction

### Testing

Verification should prove:

- material counts are derived exactly from the board state
- king-safety buckets reflect opponent attacks on king-zone squares
- pooled summary heads are routed independently from square-level heads
- the smoke-pretraining loop reports the new metrics and stays finite
