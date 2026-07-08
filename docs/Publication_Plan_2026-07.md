# GENESIS — Publication-Readiness Audit & Tier-1 Submission Plan

## Context
User asked for (1) a thorough audit of what has actually been built, (2) an honest assessment of
the best tier-1 venue achievable with full-time effort, and (3) the changes required to make the
paper publishable. Audit performed 2026-07-08 (fresh Explore-agent pass over `~/Genesis`, 11
commits, latest `cf7d2df`).

---

## Part 1 — Audit: what exists vs. what the paper promises

### Built & verified (solid foundation, ~35% of the paper's system)
- **Env core (JAX, jit+vmap):** solvable-by-construction grids (BFS flood-fill, validated vs
  independent BFS), energy budget, dynamic revisit cost `base·(1+visits)`, budget-exhaustion
  termination. 36 tests green.
- **Factored primitive interface:** action = (primitive 13-way, direction 4-way), budget masking,
  **10/13 primitives implemented & unit-tested** (P0,P1,P2,P3,P4,P5,P6,P7,P9,P12). P3/P4 are
  correctly *sub-algorithmic* (abstract frontier; agent doesn't move) — the design choice that
  protects the thesis from the "full algorithms as actions" strawman.
- **Working PPO stack:** clipped loss, GAE, entropy bonus, masked ratios, unbiased greedy eval;
  slice learns to ~94-96% on 11×11; scales to 32×32 (43% @ 325 upd).

### Missing vs. the proposal (the gap to a paper)
| Gap | Severity for publication |
|---|---|
| **PAIRED entirely absent** (no Antagonist/Adversary/regret) — a headline contribution | Blocking |
| **Only 1 topology type** (uniform random walls, density ≤0.25). No rooms/mazes/corridors ⇒ **Experiment C (zero-shot transfer) is currently untestable** | Blocking |
| **No experiment infrastructure**: no primitive-call logging, n-gram/motif mining, baselines (A*/RRT under budget), ablation harness, checkpointing, wandb, multi-seed protocol | Blocking |
| Env dimensions: **no fog, no dynamics, no recharge/penalty zones, single goal only** (2 of 5 promised dimensions partially exist) | Major — the "constraint profile no algorithm solves" claim currently isn't true of the built env |
| P8/P10/P11 unimplemented (P8 needs fog; P10/P11 are multi-step) | Major |
| Obs lacks primitive-history (13×16), occupancy/LiDAR; net is 64-hidden (docs say 128); PPO lacks LR anneal, value clip, obs norm; `lambda_budget=0` (budget-preservation reward OFF) | Moderate |
| `bench.py` benchmarks the old 4-action motor, not `step_primitive` (README's 4.8M steps/s doesn't describe the training env); no tests for the RL stack | Minor but review-visible |

---

## Part 2 — Venue assessment (honest)

**The work's identity:** a UED/curriculum RL paper with a novel twist — *sub-algorithmic search
primitives under a joint physical+computational budget*, plus a pre-registered framework for what
counts as a "discovered procedure." Closest reviewers: PAIRED (NeurIPS'20), PLR (NeurIPS'21),
ACCEL (ICML'22) community.

**Main review threats:** (a) "MiniGrid-remix" perception; (b) missing modern UED baselines
(PLR/ACCEL — reviewers will ask); (c) the emergence bet may not land; (d) overclaiming
"algorithm discovery."

**Deadline math from 2026-07-08** (verify exact dates when CFPs post):
- AAAI 2027 (~Aug 2026): ~4 weeks — not feasible.
- **ICLR 2027 (~late Sept 2026): ~11 weeks — feasible only if everything lands first try; zero slack for the core scientific risk.**
- **ICML 2027 (~late Jan 2027): ~29 weeks — the realistic tier-1 target with full-time effort.**
- NeurIPS 2027 (~May 2027): comfortable fallback; its **Datasets & Benchmarks track** is also a strong fit for GENESIS-Bench if main-track results underdeliver.

### Recommendation
**Commit to ICML 2027 as the target; treat ICLR 2027 as a stretch gate.** Concretely: execute
Phases A–B below at ICLR pace; at **week 6 hold a go/no-go**: if PAIRED training on hard maps
shows composition signal (memory/frontier primitives load-bearing in mined sequences), sprint for
ICLR; otherwise take the 4 extra months for ICML — the paper is dramatically stronger with a
landed Experiment C. De-risk throughout: TMLR (rolling) or NeurIPS D&B accept the
benchmark+framework contribution even if the emergence bet only partially lands. ICLR-culture
note: open-source JAX benchmark + pre-registered criteria + honest negative-result reporting is
exactly the framing that survives review there.

### The single most important framing change
Do **not** sell the paper as "a machine discovered a novel search algorithm" (binary, high-risk
claim). Sell it as: **"Resource-rational search: when do RL controllers *compose* sub-algorithmic
operations rather than *select* strategies?"** — with the budgeted-primitive benchmark, the
three-criteria framework, and the 6-ablation causal analysis as guaranteed contributions, and any
extracted procedure as upside. Under that framing, *either* experimental outcome is publishable;
under the original framing, only success is.

---

## Part 3 — Changes required (prioritized execution plan)

### Phase A — Close the environment & primitive gaps (weeks 1–3)
1. **Topology generators** (`generate.py`): add rooms, corridors/maze (recursive-division style,
   JAX-native), dead-end density, loop density — parameterized by a `gen_params` vector (the
   future adversary's action space, ~8–10 params for the 2D scope, not all 15). Keep flood-fill
   solvability for every type. *This unblocks Experiment C and is the highest-value env work.*
2. **Fog of war** (Dimension 3, chosen over dynamics — it's cheaper, makes P8 meaningful, and
   makes memory/occupancy load-bearing): `SearchState.known` mask; obs patch reads only known
   cells; add **accumulated egocentric occupancy map** to obs; **P8 Sensor Burst** = reveal
   radius-R (cost 5). Cut moving walls/doors and multi-goal from the paper scope (state as future
   work; the 6th ablation "static-only" becomes "fog-only").
3. **P11 Commit Path**: multi-step walk along the frontier's `g_cost` descent toward the best
   found cell (pairs with P3/P4; interruption on exhaustion). **P10 Scout Fork**: bounded-N
   virtual rollout of greedy steps over the *known* map, returns summary features into obs, cost
   8. These two introduce the multi-step pattern — implement as an inner `lax.scan` inside
   `apply_primitive`'s step, charging per-step cost.
4. **Obs & PPO hygiene** (`env.py`, `network.py`, `ppo.py`, `train.py`): primitive-history one-hot
   (13×16) in obs; hidden 64→128; LR annealing, value clipping, obs normalization; set
   `lambda_budget>0` and re-validate the 10–50× reward-scaling invariant; fix `bench.py` to
   benchmark `step_primitive`.
5. **Instrumentation (non-negotiable for the paper):** model checkpointing (`eqx.tree_serialise_leaves`),
   wandb (already in stack), **per-episode primitive-call logging** to compressed arrays (feeds
   Exp B), multi-seed runner (≥5 seeds headline, ≥3 ablations), and tests for GAE/PPO update.

### Phase B — Curriculum: the core research risk (weeks 3–6)
6. **Domain-randomization baseline at 32×32** across all topology types + fog (this alone may
   already show selection→composition pressure; it's also ablation "no adversary").
7. **PAIRED** (`paired.py`): Antagonist (~500K MLP, same action space), Adversary (small net or
   direct-parameter output over `gen_params`), regret `max(0, antag − protag)`, warmup-then-
   activate schedule. **Also implement Robust PLR** (level-replay buffer scored by regret) — it's
   ~1 day of work, often outperforms PAIRED, and preempts the #1 reviewer request. Do not
   two-playerize PAIRED (locked decision).
8. **Design "composition-forcing" eval topologies**: maps where P5-greedy provably fails (spiral
   traps, parallel dead-end corridors) and budget forbids exhaustive wall-follow — these are where
   memory/frontier/subgoal must pay off; used for the week-6 go/no-go.

### Phase C — Experiments (weeks 6–9; ICML pace if gate says so)
9. **Exp A (efficiency):** A*/RRT/end-to-end-PPO baselines **under identical energy accounting**
   (A* expansion = 3 energy — reuse P3's kernel; motor step = 1·(1+visits)). This equal-budget
   evaluation of classical algorithms is the paper's most novel measurement — make it a headline
   figure.
10. **Exp B (mining):** n-gram + context-conditioned frequency analysis over logged primitive
    calls; **operationalize the 3 criteria** — stability (>80% deployment per context class),
    transfer (same procedure on held-out classes), non-triviality (decision-tree distillation of
    obs→primitive at depth K; pre-register K before running).
11. **Exp C (zero-shot transfer):** train on topology-class subset w/ DR, test on held-out
    classes; report success AND procedure re-deployment. **Exp E:** 6 ablations (no-budget,
    no-adversary/DR-only, full-A*-as-action, no-memory, fog-only, flat-revisit-cost).
12. **Exp D (extraction):** distill top mined procedures to pseudocode, implement standalone,
    benchmark vs baselines. If nothing extractable, report honestly — framing (Part 2) keeps the
    paper alive via A/B/C/E.

### Phase D — Paper (weeks 9–11 for ICLR, else weeks 9–20 for ICML)
13. Writing, figures (learning curves w/ CIs across seeds, regret curves, primitive-usage
    evolution heatmap, mined-procedure diagrams), GENESIS-Bench cleanup + release, reproducibility
    appendix (single 12GB GPU is a *selling point* — keep the accessibility angle).

---

## Verification
- Each phase lands with its tests (target: RL-stack tests added in Phase A; suite stays green).
- Week-6 gate metric: on composition-forcing maps under PAIRED/PLR, protagonist success >
  DR-baseline success AND mined sequences show ≥1 stable multi-primitive motif involving
  {P6,P7,P9,P3,P4,P12} — measured from the primitive logs, not eyeballed.
- Headline runs: ≥5 seeds, mean±95% CI; all numbers in the paper regenerable by
  `python -m genesis.experiments.<name>` scripts checked into the repo.

## Out of scope for this paper (explicitly deferred, stated as future work)
3D/Isaac Lab (ICRA phase), Transformer controller (MLP/GRU sufficient at this scale — GRU only if
fog demands it), multi-goal objectives, moving walls/doors dynamics, recharge stations, the full
15-param adversary space, distributed multi-body extension.
