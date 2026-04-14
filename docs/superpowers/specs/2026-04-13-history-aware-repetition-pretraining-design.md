# History-Aware Repetition Pretraining Design

**Scope source:** `program.md` Position encoder history requirements and Stage 1 repetition / drawability prediction

**Standing assumption:** The user already asked for continuous execution against `program.md`, so this design treats `program.md` as the approved high-level spec and narrows it into one implementable slice.

## Goal

Add the first genuinely history-aware Stage 1 subsystem so the shared transformer is no longer limited to bare-FEN inputs when learning temporal chess structure.

This slice will cover:

- last-8-ply history tokens in the shared board representation
- irreversible-move markers for those history plies
- transformer padding-mask support for partially filled history windows
- repetition-count classification from replayed move histories

It will not yet include PGN ingestion at scale, next-move prediction from human or engine games, side-to-move consequence targets, repetition-hash buckets, or broader drawability labels beyond repetition-count classes. Those remain later Stage 1 follow-ons.

## Approaches

### Option 1: Add Repetition As Another Global Scalar On The Existing FEN Encoder

Keep the current `BoardBatch` shape and add a repetition feature or drawability bucket to the existing global feature vector.

Pros:
- smallest change surface
- no transformer or batching changes

Cons:
- does not fix the cause: repetition is not reconstructible from bare FEN alone
- would either encode incorrect values for FEN-only inputs or smuggle hidden assumptions into the model
- does not create reusable temporal inputs for later next-move or move-order tasks

### Option 2: Extend The Shared Board Representation With Explicit History Tokens

Teach the existing transformer stack to consume compact move-history tokens directly: up to the last eight plies plus irreversible-move flags, with proper padding masks for shorter histories. Then add a repetition-classification head on the pretrainer that depends on replayed histories.

Pros:
- matches the direction in `program.md`
- fixes the real representation gap instead of patching symptoms
- gives the current backbone reusable temporal inputs for later repetition, drawability, and next-move work
- keeps planner and pretrainer on one shared representation path

Cons:
- touches the core embedding and transformer plumbing
- requires new replay utilities and mask-aware tests

### Option 3: Build A Separate Sidecar History Encoder And Fuse It Later

Leave `BoardBatch` unchanged, encode move history in a second module, and fuse that sidecar representation into the pooled transformer state.

Pros:
- isolates the new functionality from current square-token code
- can support richer sequence modeling later

Cons:
- adds architectural complexity before the repo needs it
- creates a second representation path to keep in sync
- is harder to transfer into future planner and pretrainer tasks than a unified token stream

## Recommendation

Choose **Option 2**.

The current repo already has one shared square-token backbone, and `program.md` explicitly calls for history tokens as part of the position encoder. Extending that backbone with real temporal inputs is the smallest change that fixes the underlying limitation while staying reusable for later Stage 1 tasks.

## Architecture

### Board Representation

Extend `BoardBatch` with three history-specific tensors:

- `history_tokens`: padded move-token ids for up to the last eight plies
- `history_mask`: boolean validity mask for those history slots
- `history_irreversible`: boolean flags marking whether each recorded ply was irreversible

The existing `encode_fens()` path should remain supported, but it must emit empty history slots and a false history mask rather than inventing repetition information for bare FENs.

Add a replay utility that starts from a root FEN plus a UCI move list and emits per-position history records with:

- current FEN
- the last `history_len` plies in chronological order
- irreversible markers derived from the board state before each move

This replay utility becomes the single source of truth for history-aware preprocessing so later next-move and drawability slices do not each reinvent move replay logic.

### Embedding And Transformer Plumbing

Add a dedicated move-history embedding table that reuses the existing move vocabulary with one extra pad id. History tokens should be appended after the global token and 64 square tokens in the shared transformer input.

Because some positions have fewer than eight available plies, the transformer stack must gain padding-mask support. The embedder should preserve the pooled token at position zero, and the transformer trunk should accept a key-padding mask so padded history slots cannot leak signal into valid tokens.

All current backbone consumers must route that mask through unchanged high-level interfaces:

- `BaselinePlanner`
- `RecurrentPlanner`
- `RepresentationPretrainer`

The policy and value heads should stay pooled-token based. This slice changes the token stream, not the output interfaces for existing planner heads.

### Repetition Pretraining Task

Add a small history-aware pretraining path that predicts repetition-count class from replayed game histories.

Use three categorical targets:

- class `0`: current position has not occurred earlier in the replayed history
- class `1`: current position is repeated but not yet threefold
- class `2`: current position is already threefold-or-more

Derive these classes from replayed boards using `python-chess` repetition checks on real move stacks rather than heuristics from FEN alone.

Implement this as a dedicated history-pretraining batch and loss path, reusing the shared `RepresentationPretrainer` backbone but adding a repetition head over the pooled token. The existing FEN-only pretraining loss should remain intact and should not need fake repetition labels.

### Scope Boundary

This slice should stop after:

- history-aware board encoding exists
- the shared transformer can safely consume padded history tokens
- repetition targets can be built from replayed move histories
- a repetition head can train on CUDA in a smoke loop

It should not yet:

- parse large PGN corpora
- combine repetition training with the full masked-board pretraining mix
- predict next moves from game records
- add broader drawability classes like fifty-move, fortress, or insufficient-material outcomes

Those are better follow-on slices once the history representation is in place.

## Error Handling

Fail fast when:

- a replayed move is illegal from the current board state
- a supplied game record is empty or malformed
- history tensor shapes disagree with configured `history_len`
- padding masks or history flags have a different batch size than the associated board tensors

The FEN-only encoding path must continue to work without requiring synthetic history placeholders beyond the explicit empty-history representation.

## Testing Notes

The main regression risks are:

- leaking padded history slots into valid attention paths
- reversing the chronological order of the last-eight-ply window
- mislabeling irreversible plies
- silently treating unknown repetition state from bare FENs as a real zero count
- computing repetition classes from piece placement alone instead of replayed move history

Tests should pin these behaviors directly:

- replay and encoding tests for empty, partial, and full history windows
- embedding or model-forward tests proving history-aware batches preserve expected shapes
- repetition-target tests built from known twofold and threefold sequences
- loss tests for the new repetition objective
- a CUDA smoke test for the repetition-pretraining loop
