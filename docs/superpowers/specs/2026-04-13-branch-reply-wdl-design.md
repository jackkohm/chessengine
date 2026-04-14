# Branch Reply And WDL Foundation Design

**Scope source:** `program.md` structured branch generator section

**Standing assumption:** The user asked for continuous execution against `program.md`, so this design narrows the remaining branch-generator gap into one implementable slice without waiting for another manual approval turn.

## Goal

Extend the current branch generator beyond root move plus tactical hazard by adding two more structured branch fields:

- a modal reply target as a first reply-family proxy
- a branch-local WDL distribution

This is a bounded foundation slice. It does not yet attempt latent continuation codes, branch uncertainty, or diversity scoring.

## Approaches

### Option 1: Add Modal Reply Move And Branch WDL Targets

Extend each `SearchBranch` with:

- `reply_move`
- `wdl`

Train the planner to emit:

- `branch_reply_logits`
- `branch_wdl_logits`

Pros:
- materially deepens branch objects with one-step continuation semantics
- fully supported by the existing file-backed trace flow
- keeps losses and tests close to the current branch-generator foundation

Cons:
- reply family is approximated by a single modal reply move for now

### Option 2: Add Branch WDL Only

Pros:
- smallest possible extension

Cons:
- leaves the branch generator without any explicit continuation token
- less useful for the micro-planner and interpretability

### Option 3: Jump Straight To Latent Continuation Codes

Pros:
- closer to the final `program.md` vision

Cons:
- much less grounded in the current repo
- harder to supervise cleanly from the present trace fixtures

## Recommendation

Choose **Option 1**.

It is the smallest slice that actually makes branches look more like structured futures instead of just ranked root moves with risk scores.

## Architecture

### Data

Extend `SearchBranch` and the JSONL fixture so each branch contains:

- `move`
- `reply_move`
- `wdl`
- `hazard`

`build_search_trace_batch()` should derive:

- `branch_reply_targets`
- `branch_reply_legal_masks`
- `branch_wdl_targets`

The legal masks should come from the child position after applying the branch root move, so reply supervision is masked against the correct branch-local move set rather than the root legal moves.

### Model

Extend the planner heads with:

- `branch_reply_logits` shaped like branch move logits: `(batch, num_branches, move_vocab)`
- `branch_wdl_logits` shaped `(batch, num_branches, 3)`

This keeps the current root branch slots and simply enriches each slot with more structured branch semantics.

### Losses

Add:

- masked soft cross-entropy for `branch_reply_logits`
- soft cross-entropy for `branch_wdl_logits`

These should be added to `search_trace_total_loss()` and reported as component metrics.

### Testing

Verification should prove:

- branch reply targets are derived from the child position, not the root
- branch reply loss respects the branch-local legal mask
- branch WDL tensors are routed and supervised correctly
- the trace-distillation loop reports the new metrics and remains finite
