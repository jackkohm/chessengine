# Branch Uncertainty Design

**Scope source:** `program.md` structured branch generator section

**Standing assumption:** The user asked for continuous execution against `program.md`, so this design narrows another remaining branch-generator gap into one bounded slice without waiting for a fresh approval turn.

## Goal

Extend the structured branch generator with an explicit branch-uncertainty signal.

This slice builds on the current branch object, which already includes:

- root move
- modal reply target
- branch-local WDL distribution
- tactical hazard

It adds:

- `branch_uncertainty`

## Approaches

### Option 1: Regress Branch Uncertainty From Branch WDL Entropy

Use the entropy of the branch-local WDL distribution as the supervision target, normalized to `[0, 1]`.

Pros:
- grounded in existing branch trace data
- principled and cheap to derive
- aligns with the interpretation of uncertainty as outcome ambiguity

Cons:
- does not capture tactical uncertainty beyond the branch WDL distribution itself

### Option 2: Discretize Uncertainty Into Bins

Pros:
- categorical loss could be more stable

Cons:
- extra design choices for binning
- unnecessary for a first bounded slice

### Option 3: Learn Branch Uncertainty Only Indirectly Through Hazard

Pros:
- no new head

Cons:
- hazard and uncertainty are not the same thing
- leaves an explicit `program.md` branch field unimplemented

## Recommendation

Choose **Option 1**.

It is the cleanest, most defensible branch-uncertainty foundation: derive a continuous target from branch WDL entropy, regress it with an MSE-style objective, and expose it as part of the branch object.

## Architecture

### Data

Add `branch_uncertainty_targets` to `SearchTraceBatch`.

For each branch, compute:

- `entropy = -sum(p * log(p))`
- `normalized_entropy = entropy / log(3.0)`

Use the branch-local WDL target already present in the batch to derive this, so the target stays deterministic and self-consistent with the existing branch semantics.

### Model

Add `branch_uncertainty` to the planner and recurrent outputs.

Use a linear head with `num_branches` outputs, followed by `softplus`, matching the current positive root `uncertainty` head style.

### Losses

Add `branch_uncertainty_loss = mse(predicted, target)` to `search_trace_total_loss()`.

This should be reported separately from:

- root `uncertainty_loss`
- `branch_hazard_loss`

so branch uncertainty remains independently visible.

### Testing

Verification should prove:

- branch uncertainty targets match normalized entropy from branch WDL vectors
- the planner emits one branch uncertainty scalar per branch slot
- the trace-distillation loop reports `branch_uncertainty_loss`
- the full trace-distillation script remains finite after the extra loss is added
