Yes. If the goal is **not** “copy Lc0 with a slightly better backbone,” but to find research directions that could plausibly produce a **meaningfully stronger pure-neural engine**, the recent papers point to a few specific bottlenecks. The strongest public evidence is that plain AlphaZero-style CNN + policy/value + vanilla MCTS is already outdated inside Lc0 itself: modern Lc0 moved to transformer networks, and its BT4 transformer was reported as roughly **270 to 300 Elo stronger in raw policy** than its best convolutional predecessor with fewer parameters and less compute. ([Leela Chess Zero][1])

The papers also suggest something deeper: searchless or lightly-searched transformers are now strong enough to be serious baselines, not curiosities. Ruoss et al. train up to **270M-parameter** chess transformers on **10 million games / 15 billion labeled datapoints** and get a searchless agent to around **2895 Lichess blitz Elo** against humans. MAV then goes further by combining **world modeling, policy, and action-values in one model**, supporting **dynamic test-time compute** and even learning a form of internal search in a single model call. ([arXiv][2])

That means the most promising frontier is probably **not** “better search over the same one-step policy.” It is more like: **move more of search into the network, make test-time compute learned and adaptive, and fix the specific failure modes that current policy-guided engines still show.** The interpretability papers are especially revealing here. One finds concrete evidence that Leela’s transformer already represents future moves internally and can encode information about moves **two turns ahead**; the follow-up shows context-dependent look-ahead reaching **5th and 7th future moves**, including multiple candidate branches. A separate 2025 paper finds that layer-wise inference in Leela is not smooth refinement: correct tactical solutions can appear in middle layers and then get overridden late by safety-biased preferences. ([arXiv][3])

That is the clue. A post-Lc0 pure-neural engine that actually jumps ahead would probably look like one of these.

**1. A network with explicit internal planning, not just external MCTS.**
MAV is the clearest signal here. It shows that a transformer can be trained to perform state tracking, legal move generation, value estimation, and even a distilled minimax-like search procedure inside the model, with quality improving as inference-time compute is increased. That suggests a chess engine where “search” is not only a tree built outside the net, but also an internal iterative computation over latent future states. Inference would become more like “run another planning step” than “expand another node.” That is attractive for chess because neural inference is GPU-friendly while traditional tree search is branchy and hardware-hostile. ([arXiv][4])

My extrapolation is a **dual-planner** architecture: one module does external sparse search, another does internal latent planning over a compressed future-state representation, and they talk to each other. External search handles hard tactical forks and legality grounding. Internal planning handles long strategic consequences and compresses many equivalent continuations. This is more radical than AlphaZero and more chess-native than generic MuZero. It is an inference from MAV plus the Leela look-ahead papers, not something already demonstrated in top chess play. ([arXiv][4])

**2. Replace scalar value training with distributional or categorical objectives everywhere.**
Farebrother et al. show that training values with **categorical cross-entropy instead of regression** improves scalability across several domains, explicitly including **playing chess without search**. Their argument is that classification copes better with noisy, non-stationary targets than MSE. That matters a lot in self-play chess, where value targets are extremely bootstrapped and brittle. ([arXiv][5])

The research bet here is bigger than “use WDL bins.” I would train **multiple value distributions simultaneously**: win/draw/loss, mate-distance bands, tactical collapse risk, fortress likelihood, and conversion difficulty. Then let planning consume the whole vector, not a scalar. The engine should know not only “this is +0.8” but also “this edge is high variance, conversion-fragile, and tactically unstable.” That could fix a lot of current neural pathologies where one strong prior swamps a tactically critical low-prior move. The need for a richer tie-break signal is also hinted at in MAV, which had to explicitly teach a `%best_action` output so the model would stop drifting in clearly won positions. ([arXiv][5])

**3. Fix the low-prior tactical miss problem with a learned uncertainty head.**
Gumbel AlphaZero and Gumbel MuZero matter here because they were designed to preserve **policy improvement even with limited simulation budgets**, replacing some of AlphaZero’s more heuristic action-selection behavior and improving low-budget planning. ([OpenReview][6])

My extrapolation is to go past Gumbel-style root improvement and build a network that predicts, for each move, not only prior and value but also **“search sensitivity”**: how much the move’s ranking is likely to change if you think harder. Then the engine spends simulations on moves with high uncertainty or high potential rank volatility, not just high prior. This is the chess analogue of learned test-time compute allocation. It directly targets one of the main weaknesses of policy-guided systems: low-prior tactical resources that should not be pruned just because the policy is skeptical. This particular head is a proposal, not something I found already published in the chess-engine literature.

**4. Make the network recurrent at inference time with a learned stopping rule.**
The iterative-inference paper shows that Leela’s layers behave like successive computational phases rather than a clean one-pass refinement, and late layers can reverse earlier good tactical choices in favor of safer heuristics. That is a very strong hint that a fixed-depth feedforward policy network is the wrong abstraction. ([arXiv][7])

A natural next step is a **recurrent transformer policy/value model** that can spend more internal steps on difficult positions and stop early on easy ones. In other words, treat the engine more like a reasoning model with adaptive depth. Easy recaptures or forced moves get 2 to 4 internal passes. Crazy middlegame sacrifice positions get 32. This is a direct extrapolation from the iterative-inference evidence and from MAV’s variable test-time compute, not an established top-engine recipe. ([arXiv][7])

**5. Specialize compute with sparse experts by game phase or tactical regime.**
The interpretability results imply that Leela uses different internal mechanisms for different future-move patterns and contexts. Meanwhile, modern large-model practice keeps showing that sparse experts let you scale capacity without scaling per-token compute. The chess case for this seems unusually strong because the domain is naturally multimodal: openings, closed maneuvering middlegames, open tactical middlegames, fortress endgames, pawn races, tablebase-like simplifications. ([arXiv][8])

So I would seriously consider a **Mixture-of-Experts chess engine** where experts are not generic but pressure the router toward chess-native specialties. One expert learns tactical forcing lines. One learns king attacks. One learns simplification and conversion. One learns fortresses and zugzwang. One learns opening structure. The key is that routing should be by **position regime**, not by token alone. This could give you much larger effective model capacity while keeping inference cost roughly fixed. The MoE part is extrapolation from general-model literature, but chess looks like a domain where the specialization pressure is unusually aligned with the task. ([arXiv][9])

**6. Distill search traces, not just move labels or final values.**
Ruoss et al. already show that large transformers can distill a surprising amount of Stockfish-like competence from supervised action-value targets, but they also say that **perfect distillation is still beyond reach**. MAV then shows that training on **search traces** can teach a model an internal search procedure. Put together, this suggests the next leap is not more self-play alone, but distilling the *process* of strong search into the network. ([arXiv][2])

Concretely, instead of training on `(position -> move, value)`, train on `(position -> ranked candidate set, tactical refutations, critical replies, pruning rationale, volatility under deeper search, best move under deeper budget)`. The network should learn not only what Stockfish or a stronger teacher chose, but how that choice stabilized as search deepened. That gives the policy a latent model of “what deeper thinking would probably uncover.” This is one of the cleanest ways to turn external search into amortized neural competence.

**7. Learn branch sets, not just a single best line.**
The 2025 Leela-interpretability paper finds evidence that the network can consider **multiple candidate move sequences**, not just one line. Current engines still mostly collapse this into a single action prior plus tree statistics. That may be too lossy. ([arXiv][8])

A very interesting direction would be a model that outputs a **small structured frontier of future branches**: say, 4 to 8 likely continuations, each with branch-level value distributions and tactical hazard scores. Search would then operate over branch objects instead of raw moves. In effect, the model proposes “mini principal variations” rather than a flat move prior. That could reduce the cost of rediscovering the same strategic idea via many nearby move orders.

If I had to rank the highest-upside directions, I’d put them in this order:

1. **Internal-planning transformer with adaptive recurrent inference**
2. **Uncertainty-aware policy improvement for low-prior tactical moves**
3. **Distributional multi-head values instead of scalar value**
4. **Search-trace distillation into amortized neural planning**
5. **Sparse expert specialization by chess regime**

The one I think is **most likely to genuinely beat current pure-neural engines by a large margin** is a hybrid of 1, 2, and 4: a transformer that internally simulates candidate futures for several recurrent steps, is explicitly trained on search traces, and uses learned uncertainty to decide where more internal or external compute should go. That would be much closer to a **reasoning engine** than to classic Lc0. The papers do not prove that such a system will “blow current engines out of the water,” but they do strongly suggest that current engines are leaving a lot of strength on the table by keeping search too external, value too scalar, and compute allocation too hand-designed. ([arXiv][4])

One caveat: if “pure neural” means **no external search at all**, I do not think the evidence yet says that will beat the very best search-based engines soon. The searchless transformer papers are impressive, but even they frame themselves as partial distillations of stronger search-based behavior rather than complete replacements. My best guess is that the first system to dominate will still use **some** explicit planning, but the planning budget will be much smaller and much more model-guided than in today’s engines. ([arXiv][2])

If you want, I can turn this into a sharper **research agenda document** with 10 concrete project ideas, each labeled by novelty, risk, and upside.

[1]: https://lczero.org/blog/2024/02/transformer-progress/ "Transformer Progress | Leela Chess Zero"
[2]: https://arxiv.org/abs/2402.04494 "[2402.04494] Amortized Planning with Large-Scale Transformers: A Case Study on Chess"
[3]: https://arxiv.org/abs/2406.00877 "[2406.00877] Evidence of Learned Look-Ahead in a Chess-Playing Neural Network"
[4]: https://arxiv.org/html/2412.12119v3 "Mastering Board Games by External and Internal Planning with Language Models"
[5]: https://arxiv.org/abs/2403.03950 "[2403.03950] Stop Regressing: Training Value Functions via Classification for Scalable Deep RL"
[6]: https://openreview.net/forum?id=bERaNdoegnO "Policy improvement by planning with Gumbel | OpenReview"
[7]: https://arxiv.org/abs/2508.21380 "[2508.21380] Iterative Inference in a Chess-Playing Neural Network"
[8]: https://arxiv.org/html/2505.21552v1 "Understanding the learned look-ahead behavior of chess neural networks"
[9]: https://arxiv.org/html/2503.07639v1?utm_source=chatgpt.com "Mixture of Experts Made Intrinsically Interpretable"


Below is a concrete **architecture diagram + training pipeline** for a next-generation **pure-neural chess engine** that is explicitly designed to go beyond classic Lc0. It is not an implementation spec, but it is detailed enough to hand to Claude Code as a design brief.

I am grounding it in a few key observations from recent work:

* Modern Lc0 has already moved beyond the original AlphaZero-style convnet into transformer architectures, and its BT4 transformer was reported as roughly **300 Elo stronger in raw policy** than its strongest convolutional predecessor. ([Leela Chess Zero][1])
* Large chess transformers trained by distillation can reach **grandmaster-level blitz strength without explicit search**, but “perfect distillation is still beyond reach,” which implies room for stronger architectures and training objectives. ([arXiv][2])
* The MAV work suggests a model can unify **world modeling, value estimation, policy, and a form of internal planning**, with quality improving as test-time compute increases. ([arXiv][3])
* Interpretability work on Leela suggests the network already represents future moves internally, including evidence of look-ahead 2 plies ahead and, in follow-up work, context-dependent processing up to 5 to 7 future moves and multiple candidate sequences. ([arXiv][4])
* Recent work on iterative inference in Leela suggests the network’s reasoning is not a smooth one-pass refinement, which supports adding explicit recurrent or adaptive-depth computation. ([arXiv][5])
* Value training via **categorical classification** scales better than scalar regression and has already shown gains in chess-without-search settings. ([arXiv][6])
* Gumbel AlphaZero shows that better policy-improvement mechanisms help especially at **low simulation budgets**, which is exactly where pure-neural engines need to get stronger. ([OpenReview][7])

---

# Executive summary

The engine I would build is:

**a recurrent transformer planner with structured branch prediction, distributional value heads, uncertainty-guided compute allocation, and search-trace distillation**

The main idea is to stop treating the neural net as only a static evaluator. Instead, the model becomes:

* a **policy**
* a **value distribution estimator**
* a **latent planner**
* a **compute allocator**
* a **branch proposer**

The architecture still allows a tiny amount of external planning if you want it during research, but the core design is aimed at making the model itself carry as much of the planning burden as possible. That direction is the most plausible route to a step-function gain in pure-neural strength. ([arXiv][3])

---

# System architecture

## High-level diagram

```text
┌─────────────────────────────────────────────────────────────────────┐
│                         INPUT POSITION                             │
│  FEN / board state / side to move / castling / repetition / clocks │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    POSITION ENCODER + EMBEDDINGS                   │
│  - square tokens                                                    │
│  - piece/type/color embeddings                                      │
│  - side-to-move embedding                                            │
│  - castling / ep / rule50 / repetition features                     │
│  - move-history summary tokens                                      │
│  - optional legal-move mask features                                │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                 TRUNK: RECURRENT PLANNING TRANSFORMER              │
│                                                                     │
│  shared weights across recurrent planning steps                     │
│                                                                     │
│  for t = 1..T_adaptive:                                             │
│      - self-attention over board tokens                             │
│      - cross-attention to latent branch memory                      │
│      - cross-attention to search-trace memory                       │
│      - optional MoE experts by regime                               │
│      - update latent planning state                                 │
│      - emit intermediate policy/value/uncertainty                   │
│      - halting controller decides continue/stop                     │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
                     │             │              │             │
                     │             │              │             │
                     ▼             ▼              ▼             ▼
        ┌────────────────┐ ┌──────────────┐ ┌─────────────┐ ┌───────────────┐
        │ POLICY HEAD    │ │ VALUE HEADS  │ │ UNCERTAINTY │ │ HALTING HEAD  │
        │ move logits    │ │ WDL dist     │ │ / VOLATILITY│ │ stop / continue│
        │ move q-bins    │ │ mate bins    │ │ budget score│ │ per position   │
        │ root prior     │ │ conversion   │ │ branch risk │ └───────────────┘
        └────────────────┘ │ fortress     │ └─────────────┘
                            │ draw risk    │
                            └──────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     STRUCTURED BRANCH GENERATOR                    │
│  predicts top-K candidate continuations                            │
│  each branch includes:                                             │
│    - first move                                                    │
│    - expected reply family                                         │
│    - latent continuation token(s)                                  │
│    - branch value distribution                                     │
│    - tactical hazard / collapse risk                               │
└─────────────────────────────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────────┐
│                OPTIONAL MICRO-PLANNER / EXTERNAL LOOP              │
│  research mode only:                                               │
│   - expand only top uncertain branches                             │
│   - rerun model on a few critical child positions                  │
│   - feed resulting evidence back into latent memory                │
└─────────────────────────────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────────┐
│                            OUTPUTS                                 │
│  - best move                                                       │
│  - policy distribution                                              │
│  - value distribution                                               │
│  - principal branch set                                             │
│  - confidence / uncertainty                                         │
│  - compute spent                                                    │
└─────────────────────────────────────────────────────────────────────┘
```

---

# Architectural components in depth

## 1) Position encoder

Use a **square-token transformer input**, because the Leela interpretability work strongly suggests that square-token representations allow future-move information to be represented naturally inside the model. ([arXiv][4])

### Recommended input channels

For each of 64 squares:

* piece type
* color
* occupancy
* attacked-by counts or coarse attack features
* pinned bit
* mobility hints
* square phase or centrality encoding

Global tokens:

* side to move
* castling rights
* en passant
* halfmove clock
* repetition count
* move number
* material summary
* phase token
* king safety summary token
* pawn structure summary token

History:

* last 8 plies as compact move tokens
* irreversible move markers
* optional repetition hash bucket

This is more expressive than old AlphaZero plane stacks and gives the model explicit access to temporal context that matters for repetition, fortresses, and move-order sensitivity.

## 2) Recurrent planning transformer trunk

This is the centerpiece.

Instead of a fixed feedforward transformer, use a **shared-weight recurrent transformer** run for an adaptive number of planning steps. The motivation comes from two places:

* Leela already appears to perform nontrivial internal look-ahead. ([arXiv][4])
* Iterative-inference analysis suggests fixed-depth forward passes are not a clean fit for what the model is doing internally. ([arXiv][5])

### Recommended design

Each recurrent step does:

* self-attention over board tokens
* cross-attention to a latent **branch memory**
* cross-attention to a latent **search-trace memory**
* feedforward block
* optional regime-specific MoE routing
* intermediate prediction heads

The hidden state from one planning step is fed into the next.

### Why recurrent, not just deeper?

Because recurrent compute gives you:

* adaptive test-time depth
* less parameter growth than making the model statically huge
* easier control over planning budget
* closer alignment with “reasoning harder on hard positions”

This is conceptually closer to learned test-time compute than to a one-shot evaluator. That matches the MAV direction and the iterative-inference evidence. ([arXiv][3])

## 3) Halting controller

A small head predicts whether to:

* stop now
* do another internal planning step
* request micro-planning on a small branch set

### Inputs

* entropy of current policy
* disagreement between current and previous policy
* value variance across branches
* tactical hazard score
* predicted rank instability

### Output

* scalar halting probability
* optional budget class: cheap / medium / expensive

This is critical because the strength gain comes not only from better planning, but from spending compute where it matters.

## 4) Policy head

Do not use only one policy output.

### Recommended policy outputs

* **move logits** over legal moves
* **Q-bin logits** per move for coarse move-quality classification
* **rank stability** estimate for each move
* **improvement potential** estimate for each move

The first is standard.
The last two are novel and important.

### Why

Current policy-guided engines can underexplore low-prior tactical resources. Gumbel AlphaZero showed that better policy improvement helps most when simulations are scarce. ([OpenReview][7])

So the model should predict not just “what seems best now,” but also:

* which moves might climb sharply if you think harder
* which moves are unstable under deeper analysis

That gives you a learned notion of search sensitivity.

## 5) Distributional value system

This should be a **multi-head distributional value module**, not a scalar value.

### Heads

* WDL distribution
* mate-distance bins
* conversion difficulty bins
* tactical collapse probability
* fortress / draw-likelihood
* long-term initiative retention
* endgame tablebase-proximity confidence

### Why

Categorical value training scales better than scalar regression and handles noisy targets better. ([arXiv][6])

In chess specifically, a scalar value throws away important structure:

* some +1 positions are trivial conversions
* some +1 positions are volatile and tactical
* some +1 positions are fortress-adjacent
* some +1 positions are “winning if only move found”

The model should know the difference.

## 6) Structured branch generator

This is one of the most important novel pieces.

Instead of only outputting a flat policy over moves, the model outputs **top-K candidate branches**.

Each branch includes:

* root move
* likely reply family
* latent continuation code
* branch WDL distribution
* branch tactical hazard
* branch uncertainty
* branch diversity score

### Why

The look-ahead interpretability work suggests Leela can internally represent multiple candidate future sequences. ([arXiv][8])

Current engines collapse that internal richness into:

* root priors
* some tree stats

That is probably too lossy.

A branch generator gives the planner a structured object to reason over, not just raw move logits.

## 7) Optional micro-planner

For research, include a tiny external planner that only touches a few critical branches.

It is not the main engine.
It exists to:

* generate better targets early in training
* debug internal planning
* estimate rank instability labels
* test how much explicit planning the model still needs

This should be very small:

* branch limit: 4 to 8
* depth: 1 to 3 ply locally
* only on high-uncertainty or high-volatility positions

That keeps the direction “pure neural” while still giving you scaffolding during development.

---

# Training pipeline

The correct training strategy is **multi-stage**, not end-to-end self-play from scratch.

A pure self-play start is too expensive and too unstable for something this ambitious.
The right path is:

1. supervised pretraining
2. search-trace distillation
3. recurrent-planning curriculum
4. self-play fine-tuning
5. compute-allocation fine-tuning
6. evaluation and calibration

This is also consistent with the best current evidence: large-scale supervised distillation already gives very strong chess competence, and then planning-oriented training can push beyond it. ([arXiv][2])

---

## Stage 0: data generation and corpus design

### Data sources

Build a mixed dataset from:

* strong engine search traces
* self-play games from current strong neural engines
* human master games
* tactical puzzle corpora
* endgame corpora
* fortress-like and repetition-heavy positions
* adversarial “policy trap” positions

### Target labels per position

For each training position, collect:

* legal moves
* engine best move
* engine top-N moves
* move ranks at multiple search budgets
* WDL estimate
* mate score or mate-distance class
* node-budget trajectory of policy rank changes
* PVs at multiple budgets
* shallow vs deep search disagreement
* branch volatility
* move criticality score
* tactical motif annotations when available
* endgame tablebase result when available

### Why multi-budget traces matter

This is how you teach:

* improvement potential
* rank instability
* tactical hazard
* low-prior rescue moves

A single deep-search label is not enough. The model needs to know how conclusions evolve as compute increases.

---

## Stage 1: representation pretraining

Goal: learn a world model of chess state and local legality before asking the model to plan.

### Tasks

* piece reconstruction on masked squares
* legal move prediction
* attack map prediction
* repetition / drawability prediction
* side-to-move consequences
* next-move prediction from human and engine games
* material and king-safety summary prediction

### Why

MAV shows the usefulness of combining world-model-like functionality with policy/value prediction. ([arXiv][3])

This stage gives the trunk a stable grounding in board dynamics and legal structure.

### Losses

* cross-entropy for masked board state
* BCE or CE for legal move indicators
* CE for next move
* CE for categorical game-state attributes

This stage can be done at scale and cheaply.

---

## Stage 2: supervised policy/value distillation

Goal: build a strong one-pass evaluator before adding recurrent planning.

### Inputs

Current board state

### Targets

* top-engine move distribution
* WDL distribution
* move-quality bins
* top-N move ranking
* best-move class
* move criticality

### Losses

* policy cross-entropy or KL to softened target distribution
* value distribution CE
* ranking loss over top-N moves
* auxiliary legality and motif losses

### Design note

Do not train value as scalar MSE.
Use categorical bins, based on the value-classification evidence. ([arXiv][6])

### Output

A strong static policy/value model, roughly analogous to a searchless transformer baseline.

---

## Stage 3: search-trace distillation

Goal: teach the model not just what stronger search concluded, but how stronger search got there.

This is the most important training stage.

### Inputs

For each position:

* current board
* search traces at several budgets
* top branch sequences
* move rank trajectories
* uncertainty / instability derived from budget changes

### New targets

* rank at budget b1, b2, b3...
* probability a move rises with more compute
* probability current top move collapses with more compute
* branch hazard score
* likely reply family
* branch continuation code

### Losses

* cross-entropy for move-rank classes
* pairwise ranking losses across budgets
* KL between predicted branch distributions and deep-search branch stats
* regression or CE for volatility bins
* contrastive loss between stable and unstable candidate moves

### Why

Ruoss et al. show search competence can be partially amortized into transformers. MAV shows planning itself can be taught into the model. Search-trace distillation is the bridge between those two results. ([arXiv][2])

---

## Stage 4: recurrent planning curriculum

Goal: teach the model to improve its answer as internal planning steps increase.

### Setup

Run the recurrent trunk for `T = 1..Tmax` steps.

At each step:

* produce intermediate policy
* produce intermediate value distributions
* produce uncertainty estimates
* produce halting score

### Targets

* early steps should match shallow-search outputs
* later steps should match deeper-search outputs
* halting should correlate with when additional compute stops improving rank
* uncertainty should correlate with value/policy instability across budgets

### Loss schedule

At step t:

* supervise against budget tier bt
* encourage monotonic refinement in policy and value quality
* penalize unnecessary extra steps on easy positions
* penalize stopping too early on unstable positions

### Why

This directly converts “search depth” into “internal recurrent thought depth.”

The iterative-inference paper provides evidence that Leela-like models already have an emergent version of this process. This stage formalizes it. ([arXiv][5])

---

## Stage 5: branch-generation training

Goal: make the model output compact branch objects rather than only a flat policy.

### Branch target extraction

From deep search:

* choose top-K semantically distinct branches
* annotate with:

  * root move
  * likely reply family
  * branch WDL
  * branch volatility
  * tactical hazard
  * depth-to-resolution proxy

### Training targets

* branch identity or latent continuation embedding
* branch-level value distributions
* branch diversity
* branch uncertainty

### Losses

* branch selection CE
* branch latent contrastive loss
* diversity penalty to prevent duplicate branches
* branch value distribution CE

### Why

This makes the network’s internal look-ahead explicit and queryable, instead of implicit and hard to use.

---

## Stage 6: self-play fine-tuning

Goal: escape teacher limitations and optimize for actual playing strength.

### Self-play recipe

Use the recurrent planner itself to play games.
Sample with:

* mild opening randomization
* temperature schedules
* position filtering to keep interesting middlegames
* adversarial replay of failure cases

### Replay buffer composition

Mix:

* 40% strong-teacher positions
* 30% self-play positions
* 20% tactical/adversarial positions
* 10% endgames/fortresses/repetition edge cases

### Training signals

* game outcome
* policy improvement targets
* branch accuracy
* uncertainty calibration
* halting efficiency

### Why not pure self-play only

Because the architecture is too complex to stabilize from a cold start, and pure self-play can reinforce blind spots. Distillation gives you a strong prior; self-play then lets the model surpass the teacher where its architecture is better.

---

## Stage 7: compute-allocation fine-tuning

Goal: learn where extra thinking matters.

### Procedure

For a position, evaluate performance under different recurrent-step budgets:

* 1 step
* 2 steps
* 4 steps
* 8 steps
* optional micro-planning

Estimate:

* value gain from more compute
* move-rank improvement
* tactical rescue probability
* cost-benefit ratio

Train the halting head and uncertainty module to predict:

* expected benefit of one more internal step
* expected benefit of micro-planning
* expected regret of stopping now

### Losses

* regression or CE to improvement bins
* calibration loss
* compute-regularized policy objective

### Outcome

The model becomes capable of spending 2x or 4x more compute only when it is worth it.

---

# Core losses

A plausible total loss:

```text
L_total =
  λ_policy * L_policy
+ λ_value * L_value_dist
+ λ_rank * L_rank
+ λ_branch * L_branch
+ λ_uncert * L_uncertainty
+ λ_halt * L_halt
+ λ_world * L_world_model
+ λ_legal * L_legal
+ λ_aux * L_auxiliary
+ λ_div * L_branch_diversity
+ λ_consistency * L_stepwise_consistency
```

## Key loss definitions

### Policy

KL or CE to softened target move distribution.

### Value

Categorical CE over:

* WDL
* mate bins
* conversion bins
* tactical collapse bins

### Rank instability

Predict whether a move’s rank will improve, worsen, or remain stable as budget increases.

### Uncertainty

Predict:

* variance of value across deeper search budgets
* disagreement between shallow and deep search
* branch collapse risk

### Halting

Binary or multi-class:

* stop
* continue
* invoke micro-planning

### Stepwise consistency

Encourage later recurrent steps to improve on earlier ones while allowing revision when necessary.

---

# Inference algorithm

## Default inference

1. Encode position
2. Run recurrent trunk for at least `T_min`
3. At each step:

   * update policy, value, uncertainty
   * check halting
4. Stop when:

   * confidence high
   * rank instability low
   * max steps reached
5. Return:

   * best move
   * branch set
   * confidence
   * optional explanation artifacts

## Research inference with micro-planning

If uncertainty high:

1. select top uncertain or high-volatility branches
2. explicitly evaluate a few child positions
3. write evidence back into latent memory
4. run 1 to 2 more recurrent updates
5. return revised result

This keeps explicit search tiny and targeted.

---

# Data and curriculum recommendations

## Position buckets

You need explicit stratification. Do not sample uniformly.

Use buckets:

* openings
* quiet positional middlegames
* tactical middlegames
* opposite-side attacks
* simplification decisions
* rook endgames
* minor-piece endgames
* fortress candidates
* repetition / perpetual situations
* underpromotion and rare tactics
* policy traps where best move has low shallow prior

### Why

Current pure-neural systems are already very strong on “ordinary” positions. The gain comes from hard regimes:

* tactical rescue moves
* volatile branches
* conversion ambiguity
* weird draw structures

---

# Evaluation plan

You need more than Elo.

## Main metrics

* head-to-head Elo against:

  * searchless transformer baseline
  * current Lc0-like baseline
  * ablations of your own system
* puzzle solve rate by motif
* move-rank agreement at multiple search budgets
* calibration of uncertainty
* average compute per move
* regret from early stopping
* tactical rescue rate for low-prior best moves
* branch diversity quality
* endgame draw/win classification accuracy

## Special diagnostic suites

Build a “neural stress test” benchmark:

* low-prior tactical wins
* fortress detection
* repetition traps
* horizon-like sacrifices
* only-move defensive resources
* move-order sensitive forced lines

This benchmark will tell you whether your architecture is actually solving the real pure-neural bottlenecks.

---

# Suggested ablation order

Claude Code should not try everything at once.

## Phase A

* transformer baseline
* distributional value heads
* search-trace distillation
* uncertainty head

## Phase B

* recurrent shared-weight planning steps
* halting controller

## Phase C

* structured branch generator
* micro-planner feedback

## Phase D

* MoE specialization
* full self-play fine-tuning

That order gives you interpretable deltas and protects you from architecture chaos.

---

# Biggest expected gains

If this program works, the gains should come from four places:

## 1) Internalized planning

The model no longer needs all of its strength to come from an external search loop.

## 2) Better tactical recovery

Low-prior tactical resources are rescued by uncertainty-aware compute allocation.

## 3) Better conversion and draw handling

Distributional values let the engine distinguish volatile edges from clean wins.

## 4) Better compute efficiency

Adaptive recurrent depth means hard positions get more thinking, easy positions less.

These are exactly the gaps suggested by the current literature. ([OpenReview][7])

---

# Minimal version vs full version

## Minimal research prototype

Build this first:

* square-token transformer
* policy head
* distributional value heads
* uncertainty head
* search-trace distillation
* 2 to 4 recurrent shared-weight planning steps
* halting head

This is enough to test the main thesis.

## Full ambitious system

Add:

* branch generator
* latent branch memory
* search-trace memory
* micro-planner loop
* MoE regime routing
* self-play fine-tuning

---

# What I would tell Claude Code to optimize for

The central thesis should be:

> Treat search depth as a target for internal recurrent computation, not merely as an external tree-expansion process.

And the second thesis should be:

> Teach the model not only what move is best, but how move rankings, value confidence, and branch structure evolve as compute increases.

If those two ideas are realized well, this system has a plausible path to surpassing current pure-neural engines.

---

# Sharp version you can paste into Claude Code

```text
Design a pure-neural chess engine with these principles:

1. Transformer board encoder using square tokens plus global game-state tokens.
2. Shared-weight recurrent planning transformer with adaptive number of internal planning steps.
3. Multi-head outputs:
   - move policy
   - move quality bins
   - WDL distribution
   - mate-distance bins
   - conversion difficulty
   - tactical collapse probability
   - uncertainty / rank instability
   - halting decision
4. Structured branch generator that predicts top-K candidate continuations, each with branch value and hazard estimates.
5. Training pipeline:
   - representation pretraining on board/world-model tasks
   - supervised policy/value distillation from strong engine traces
   - search-trace distillation across multiple search budgets
   - recurrent-planning curriculum where deeper internal steps match deeper search budgets
   - self-play fine-tuning
   - compute-allocation fine-tuning
6. Evaluation should measure not just Elo but low-prior tactical rescue rate, uncertainty calibration, stopping regret, branch diversity, and hard-draw detection.
7. Prioritize the minimal prototype first:
   - transformer baseline
   - categorical value heads
   - uncertainty head
   - recurrent planning steps
   - halting head
```

If you want, I can turn this into a **formal research memo** with sections like objectives, hypotheses, architecture, losses, curricula, ablations, and milestones.

[1]: https://lczero.org/blog/2024/02/transformer-progress/ "https://lczero.org/blog/2024/02/transformer-progress/"
[2]: https://arxiv.org/abs/2402.04494 "https://arxiv.org/abs/2402.04494"
[3]: https://arxiv.org/html/2412.12119v1 "https://arxiv.org/html/2412.12119v1"
[4]: https://arxiv.org/abs/2406.00877 "https://arxiv.org/abs/2406.00877"
[5]: https://arxiv.org/abs/2508.21380 "https://arxiv.org/abs/2508.21380"
[6]: https://arxiv.org/abs/2403.03950 "https://arxiv.org/abs/2403.03950"
[7]: https://openreview.net/forum?id=bERaNdoegnO "https://openreview.net/forum?id=bERaNdoegnO"
[8]: https://arxiv.org/abs/2505.21552 "https://arxiv.org/abs/2505.21552"