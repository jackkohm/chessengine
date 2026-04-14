# Self-training Elo tracking design

_Design spec for staged self-training, internal Elo tracking, and persistent rating plots in `neuralchessengine` — 2026-04-14._

---

## 🎯 Goal

Add a run-oriented training and evaluation pipeline that can:

- start from the current resumable self-train loop
- save immutable planner checkpoints at evaluation points
- measure each evaluated checkpoint against a fixed internal anchor
- append durable rating records after every evaluation
- redraw a persistent Elo curve that gains a new point over time
- remain compatible with a later external-engine anchor without rewriting stored history

This slice is intentionally scoped to the first useful version of rating tracking. It should let the user start training immediately, inspect trend direction over time, and avoid pretending the initial metric is more absolute than it is.

Phase-one Elo in this design means **internal relative Elo versus the run's frozen round-0 checkpoint**. It is a project-local strength scale, not a claim of absolute engine Elo. Future external anchoring can add a second series without invalidating the phase-one records.

## 🧭 Approaches

### Option 1: Single-anchor relative Elo only

Freeze the round-0 checkpoint, evaluate every later checkpoint only against that anchor, convert the smoothed head-to-head score into an Elo delta, and plot the resulting series.

Pros:

- fastest path to a stable, append-only curve
- easiest to explain and test
- avoids ambiguous ladder recalibration when the baseline pool changes

Cons:

- less informative than a broader evaluation suite
- score noise against one anchor can move the plotted value more than desired

### Option 2: Hybrid staged internal tracking now, external anchor later

Use round-0 as the required plotted anchor, record additional diagnostic matches against simple internal baselines, and keep the evaluator/persistence format generic enough to plug in Stockfish or `cutechess-cli` later.

Pros:

- gives a stable primary curve now
- preserves richer match evidence for later analysis
- keeps the code shape ready for external anchoring without blocking immediate training

Cons:

- slightly more moving parts than a single-metric implementation
- requires clear labeling so diagnostics are not confused with the primary Elo series

### Option 3: External-engine-first evaluation

Delay the whole feature until Stockfish-compatible tooling is installed, then estimate ratings only against an external engine reference pool.

Pros:

- better long-term interpretability
- closer to what users mean by "real Elo"

Cons:

- blocks immediate training and tracking
- depends on tooling that is not currently present in the environment
- over-scopes the first iteration

### Recommendation

Choose **Option 2**.

The repo already has the key pieces needed to train and play matches in-process: `run_selftrain_loop()`, planner checkpoint export, `load_model_match_selectors()`, and `play_selfplay_game()`. The most practical next step is to wrap those into a run-level experiment pipeline that produces a **stable internal Elo curve now**, while explicitly reserving room for a future external-engine series once the tooling is installed.

## 🏗️ Architecture

### Pipeline overview

```mermaid
flowchart LR
    accTitle: Self-training Elo loop
    accDescr: A training run saves immutable checkpoints, evaluates selected checkpoints against internal anchors, appends durable match and rating records, and redraws a persistent Elo curve after each evaluation.

    train_loop[⚙️ Self-train loop]
    freeze_ckpt[📦 Freeze planner checkpoint]
    run_matches[🧪 Run evaluation matches]
    match_log[📝 Match results JSONL]
    rate_point[📊 Compute relative Elo point]
    ratings_csv[📝 Ratings CSV]
    elo_plot[📊 Elo curve PNG]
    external_anchor[🔌 External anchor backend later]

    train_loop --> freeze_ckpt --> run_matches
    run_matches --> match_log --> rate_point --> ratings_csv --> elo_plot
    external_anchor -.-> run_matches

    classDef primary fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef success fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef neutral fill:#f3f4f6,stroke:#6b7280,stroke-width:2px,color:#1f2937
    classDef accent fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#3b0764

    class train_loop,run_matches primary
    class freeze_ckpt,ratings_csv,match_log neutral
    class rate_point,elo_plot success
    class external_anchor accent
```

### Run orchestration

Add a top-level experiment script that owns an entire training run instead of only one training invocation. Its responsibilities are:

1. create a run directory and freeze the initial planner checkpoint as `round-0000`
2. invoke the existing self-train loop for bounded increments
3. freeze immutable planner checkpoints at configured evaluation rounds
4. evaluate those checkpoints against the run's frozen internal anchor plus optional diagnostics
5. append rating records and redraw the plot after each evaluation

The current `scripts/run_selftrain_loop.py` remains the low-level training primitive. The new experiment layer should orchestrate it rather than fold Elo logic into the existing training loop internals.

### Evaluation model

Phase one uses a **required primary anchor** and **optional diagnostics**:

- required primary anchor: the run's frozen `round-0000` planner checkpoint
- optional diagnostic opponent: `FirstLegalMove` or another deterministic internal baseline
- optional diagnostic opponent: the previous evaluated checkpoint, for short-horizon regression detection

Only the primary anchor defines the plotted Elo series. Diagnostic opponents are recorded for sanity checks but should not silently redefine the y-axis.

Each primary evaluation should use a fixed opening suite and color balancing:

- a small, curated list of start FENs, including `chess.STARTING_FEN`
- the same opening suite for every evaluated checkpoint in the run
- both color assignments for each checkpoint-vs-anchor pairing
- an even total game count so color balance is exact

This keeps the relative curve more stable than repeatedly measuring from only one deterministic start position.

### Rating model

For phase one, compute **relative Elo versus round 0** from the match score against the frozen round-0 checkpoint only.

Use a smoothed score to avoid infinite Elo when the evaluated checkpoint wins or loses every game:

- `points = wins + 0.5 * draws`
- `score_hat = (points + 1.0) / (games + 2.0)`
- `relative_elo_vs_round0 = 400 * log10(score_hat / (1 - score_hat))`

Design choices:

- `round-0000` is fixed at `0.0`
- every plotted point is the latest checkpoint's `relative_elo_vs_round0`
- the curve is append-only and does not backfill old points when later diagnostics or anchors are added
- the metric name should be explicit in storage and plot labels so it is not misread as absolute Elo

This is simpler and more stable than an evolving multi-anchor ladder for the first version, while still producing an Elo-shaped strength curve that can gain points over time.

### Artifact layout

Each training run should keep its own durable history under one run-specific directory:

| Path | Purpose |
| --- | --- |
| `artifacts/selftrain/<run_id>/pretrainer-latest.pt` | resumable latest pretrainer state |
| `artifacts/selftrain/<run_id>/planner-latest.pt` | latest runnable planner checkpoint |
| `artifacts/selftrain/<run_id>/planner-round-0000.pt` | frozen round-0 anchor |
| `artifacts/selftrain/<run_id>/planner-round-####.pt` | immutable evaluated checkpoints |
| `artifacts/selftrain/<run_id>/training-rounds.jsonl` | raw training-loop records |
| `artifacts/selftrain/<run_id>/elo/match_results.jsonl` | one record per played evaluation game |
| `artifacts/selftrain/<run_id>/elo/ratings.csv` | one row per evaluated checkpoint |
| `artifacts/selftrain/<run_id>/elo/elo_curve.png` | persistent rating plot updated after each eval |

The rating CSV should store enough context to regenerate the plot later without replaying games:

- `run_id`
- `round_index`
- `checkpoint_path`
- `relative_elo_vs_round0`
- `anchor_checkpoint_path`
- `wins`
- `draws`
- `losses`
- `games`
- `score`
- `opening_suite_name`
- `device`
- `steps`

### Code boundaries

The new code should stay additive and aligned with current extension points:

- keep `src/neuralchessengine/training/selftrain_loop.py` as the training primitive
- add an evaluation module for checkpoint-vs-checkpoint match execution and score aggregation
- add a rating-history module for JSONL/CSV persistence and Elo computation
- add a plotting module using Matplotlib's object-oriented API for `elo_curve.png`
- add a new top-level experiment script that composes training, evaluation, persistence, and plotting

The existing watch-play CLI remains a human-facing demo path. The Elo evaluator should reuse the same checkpoint-loading and in-process match primitives, but produce structured outputs instead of human-readable move logs.

## 🛡️ Error handling

Fail fast when:

- the requested device is invalid or unavailable
- the round-0 anchor checkpoint cannot be created
- the opening suite is empty
- the requested game count is odd when color-swapped evaluation is required
- an evaluation checkpoint path is missing or malformed
- the run directory already contains incompatible rating history for a different run configuration
- the primary anchor score cannot be computed because zero games were actually played

Guardrails for correctness:

- label the plotted series as `relative_elo_vs_round0`
- never silently fall back from external anchoring to internal anchoring; the backend choice must be explicit
- write JSONL, CSV, and PNG artifacts atomically enough that interrupted runs do not corrupt the prior good state
- keep immutable evaluated checkpoints separate from `*-latest.pt` so old Elo points remain reproducible

If external-engine tooling is not installed, the design should still allow the training run to continue with the internal evaluator and simply keep the external backend disabled.

## 🧪 Testing and scope boundaries

### Testing notes

The main regression risks are:

- using a misleading rating label for what is still an internal metric
- recomputing or overwriting prior Elo points instead of appending a stable history
- match asymmetry from single-color or single-opening evaluation
- losing reproducibility by evaluating moving `latest` checkpoints instead of frozen round checkpoints
- corrupting rating files or plots after an interrupted append

Tests should pin these directly:

- unit coverage for score smoothing and `relative_elo_vs_round0` conversion
- unit coverage for opening-suite expansion and color-swapped pairing counts
- unit coverage for ratings CSV append semantics and point ordering
- unit coverage for plot regeneration from existing CSV rows
- integration coverage for a tiny training run that emits `planner-round-0000.pt`, an evaluated later checkpoint, `match_results.jsonl`, `ratings.csv`, and `elo_curve.png`
- integration coverage that a resumed run appends a new Elo point instead of replacing prior history

### Scope boundary

This design should stop after:

- a run can train and freeze evaluated checkpoints
- each evaluated checkpoint gets a relative Elo point versus round 0
- a persistent plot gains a new point over time
- diagnostic match data is preserved for later analysis
- the storage and evaluator shape are ready for a future external anchor backend

It should not yet:

- claim absolute Elo against Stockfish or public rating pools
- depend on `cutechess-cli` or any external engine binary being present
- introduce tournament management, SPRT, or large gauntlet scheduling
- backfill historical ratings from older runs automatically
- redesign the existing self-train loop around distributed training or GPU scheduling

That keeps the first iteration focused on the user's immediate goal: **start training now, see whether checkpoints are improving, and keep a growing Elo curve inside the repo.**
