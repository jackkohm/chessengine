# Representation Pretraining Foundation Design

**Scope source:** `program.md` Stage 1 representation pretraining

**Standing assumption:** The user already asked for continuous execution against `program.md`, so this design treats `program.md` as the approved high-level spec and narrows it into one implementable slice.

## Goal

Add a first Stage 1 pretraining subsystem that teaches the shared transformer backbone basic chess state structure before further planning-oriented training. This foundation slice will cover three tasks from `program.md`:

- masked piece reconstruction on square tokens
- legal move prediction
- attack map prediction

It will not yet include repetition/drawability targets, next-move prediction from game corpora, or richer history-aware inputs. Those remain later Stage 1 follow-ons.

## Approaches

### Option 1: Separate Pretraining Module Reusing The Existing Backbone

Create a dedicated pretraining package that reuses `SquareTokenEmbedder` and `TransformerTrunk`, but exposes pretraining-specific heads and losses instead of modifying the current planner interface.

Pros:
- keeps Stage 1 isolated from the current supervised/distillation code paths
- reuses the same tokenization and trunk classes, so pretrained weights stay transferable
- easier to test and iterate without destabilizing planner outputs

Cons:
- adds a parallel model entrypoint and smoke script
- weight transfer into later planner checkpoints is a later task, not solved in this slice

### Option 2: Add Auxiliary Pretraining Heads Directly To `RecurrentPlanner`

Attach masked-board and legality heads to the existing planner outputs and train them in the same model class.

Pros:
- one model class
- no separate pretraining API

Cons:
- pollutes the planner interface with training-only heads
- makes Stage 1 and Stage 2 tightly coupled before the pretraining task mix is stable
- increases regression risk in already-working planning paths

### Option 3: Start With Only Legal-Move Prediction

Implement a minimal legality-only pretraining task on the current backbone.

Pros:
- smallest change surface
- very cheap to train

Cons:
- too narrow for the stated Stage 1 goal
- misses masked board-state grounding and local attack structure

## Recommendation

Choose **Option 1**.

It is the smallest design that still behaves like real Stage 1 representation pretraining. It gives the trunk a separate world-model-style objective, preserves the current planner interfaces, and keeps follow-on Stage 1 additions like repetition or next-move targets easy to layer in later.

## Architecture

### Data

Add a `pretrain` package with a `PretrainBatch` dataclass and batch builder that starts from lists of FENs.

For each board:
- encode the original square tokens and globals with the current board encoder
- derive a masked-board input by replacing a deterministic subset of occupied squares with a dedicated mask token
- keep the original piece tokens as reconstruction targets
- derive legal move targets from the existing legal-move mask
- derive attack map targets by marking which squares are attacked by White and by Black

The batch should carry:
- masked `BoardBatch` input
- `masked_square_targets`
- `masked_square_mask`
- `legal_move_targets`
- `attack_map_targets`

### Model

Create `RepresentationPretrainer` in a dedicated module.

It will reuse:
- `SquareTokenEmbedder`
- `TransformerTrunk`

It will add:
- a per-square reconstruction head over the 64 square tokens
- a pooled legal-move head over the move vocabulary
- a per-square attack-map head that predicts attacked-by-white and attacked-by-black

The existing embedder must reserve one additional square-token id for the mask token. That should expand the square-token embedding table from 13 entries to 14 entries without changing the existing board encoding ids.

### Losses

Use a multi-task pretraining loss:

- cross-entropy on masked squares only
- BCE-with-logits for legal move prediction
- BCE-with-logits for attack map prediction

Report component metrics plus a summed loss, matching the current repo style.

### Training And Verification

Add a small smoke-training loop on CUDA, parallel to the existing supervised smoke loop:

- build a deterministic pretraining batch from a tiny synthetic FEN list
- train for a few steps on GPU
- return a summary with total loss and component losses

Verification should include:
- unit tests for deterministic masking and target derivation
- unit tests for pretrainer output shapes
- unit tests for loss reporting and masking semantics
- an integration test for the CUDA smoke-pretraining loop

## Error Handling

Fail fast when:
- a pretraining batch would contain zero masked squares in a row
- FEN inputs are empty
- tensor shapes do not match batch size or expected square count

The masking logic should force at least one masked occupied square per row so the reconstruction loss is always defined.

## Testing Notes

The most important regression risks are:

- using the wrong square-token id for masking
- reconstructing unmasked squares instead of masked ones only
- mixing up attack-map channel order
- accidentally bypassing the masked input and reconstructing from the original board

The tests should pin these semantics directly rather than only checking output shapes.
