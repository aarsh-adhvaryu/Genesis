# GENESIS — audit, the tier-1 diagnosis, and the plan (2026-08-18)

## Context

Full repo pass: are we done, what's left, where are we stuck, and what a conference paper
additionally requires. On the venue question the standard is **tier-1, and if the work can't reach
it then something is wrong with what we've built** — so this is written to that standard rather
than to a fallback.

[`RESUME.md`](RESUME.md) named exactly one decisive open number — the roughness↔A\*-usage
correlation on the finished fog-off run, pre-registered at `|corr| > 0.3`. It had never been
measured. It is measured here, along with the per-algorithm baseline/VBS analysis the docs list as
"required for any venue, not built," and a re-measurement of the older fog agent. Three new results,
all below. They say the answer is not "polish harder" — it is that **three engineering decisions
each removed the source of difficulty**, and the regime we abandoned is the one where the paper lives.

---

## Part 1 — Measurements (2026-08-18)

### 1.1 The fog-off agent: the pre-registered test FAILS

`runs/v2_128_nofog/ckpt` @ update 1000, 256 greedy episodes:

| metric | value |
|---|---|
| greedy success | 81.6 % |
| **corr(roughness, A\*-share)** | **+0.109** (threshold was 0.3 → **fails**) |
| action share | **Idle 53.9 %**, Follow 38.6 %, Plan-Greedy 3.8 %, Plan-A\* 3.1 %, Plan-Dijkstra 0.7 %, Sense 0 % |

Per-roughness-quartile A\* share: 1.0 / 2.3 / 6.7 / 4.1 % — noise. This falsifies the claim
currently in [`../README.md`](../README.md) and [`RESUME.md`](RESUME.md) that the fog-off run shows
"early YES … A\* 4.5 % > greedy 3.3 %" (that was read at ~220 updates; at 1000 they are level and
both marginal). The run also barely moved: 78.5 % at update 1 (warm-started) → 83.2 % at update 1000.

### 1.2 The environment has almost no selection headroom

96 fresh maps, each algorithm run alone under identical energy accounting
(`total = n_expanded × PLAN_UNIT + terrain-weighted walk`):

| algorithm | completes within the 1024-expansion budget | VBS picks it |
|---|---|---|
| A\* | 36.5 % | 21.0 % |
| Dijkstra | 14.6 % | **0.0 %** |
| Greedy | 83.3 % | 79.0 % |

**SBS-Greedy solves 98.8 % of maps at only +3.8 % energy over VBS.** Perfect per-map selection is
worth ~4 %. And 15/96 maps admit no usable route from any algorithm → portfolio ceiling ≈ 84 %,
with the agent at 81.6 %. **The controller is within ~3 points of its tools' ceiling. It is not
underperforming; the instrument is blunt.**

Three structural causes, each independently fatal to the "algorithm portfolio" framing:
- **Dijkstra is provably dominated.** Manhattan `h` is admissible (terrain ≥ 1 is asserted at
  [config.py:132](../genesis/config.py#L132)), so A\* never expands more for the same optimal answer.
  0/81 wins is not bad luck, it is arithmetic.
- **The plan budget truncates A\* exactly where A\* would pay.** The premise was validated at 32×32
  (`CLAUDE.md`: "ROUGH Greedy 141.5 vs A\* 52.2"); at 128×128 A\* blows the 1024-expansion cap on
  ~64 % of maps, and an incomplete search is **discarded entirely** — Follow is gated on
  `plan_found` at [portfolio_env.py:194](../genesis/portfolio_env.py#L194).
- **Roughness does not discriminate.** corr(roughness, total energy) = +0.37 for A\*, +0.48 for
  Greedy. The one observable added to the obs for this purpose raises both costs alike.

### 1.3 The decisive one: the **fog** agent is far more interesting than the fog-off agent

Same analysis on `runs/v2_128/ckpt` (fog ON, 6000 iters):

| | **fog ON** (6000 it) | fog OFF (1000 it) |
|---|---|---|
| greedy success | 71.1 % | 81.6 % |
| **Idle** | **5.0 %** (0.0 % on solved episodes) | **53.9 %** |
| **Sense** | **20.3 %**, and *adaptive* | 0 % (masked when fog is off) |
| adaptive sensing | Sense **6.5 %** on uncluttered maps vs **27.6 %** on cluttered; corr(wall\_frac, Sense) = **+0.281** | n/a |
| **re-planning** | **10.4 plans/episode, 92.2 % of episodes re-plan** | ≈ 2.4 plans/episode (derived) |
| algorithm selection | none (A\* 0.6 %, Dijkstra 0.0 %) | none |

**Turning fog off bought +10 points of success and destroyed every interesting behaviour.** Under
fog the controller is an active, information-purchasing, continuously re-planning agent that spends
4× more on sensing when the map is cluttered — resource-rational behaviour on the *information*
axis that was never programmed. With fog off it degenerates into "plan once, follow, idle out the
clock." We optimized raw success and it walked us out of the interesting regime.

---

## Part 2 — Are we done? (system yes, science no)

**Engineering ~90 %. Publishable result ~25 %.** 125 tests pass; repo clean and level with origin.

**Built and genuinely good:** JAX env core (solvable-by-construction generation validated against
independent BFS, 4 topology families, fog, weighted terrain, energy budget, 128×128 on one 12 GB
GPU); the budget-capped best-first kernel with swappable priority key
([portfolio.py](../genesis/portfolio.py), optimality tested vs BFS, vmappable); v2 env + PPO with
checkpoint/resume/warm-start behind a config fingerprint guard; live dashboard; run logger;
multi-seed runner; and v1 (13 atoms, curriculum, PAIRED) kept as an honest superseded ablation.

**Not built — the gap to a paper:**

| Missing | Why it blocks |
|---|---|
| **Baseline / VBS / SBS harness** | no `vbs`/`oracle`/`baseline` module exists. Part 1.2 was a throwaway script. Without it, "81.6 % success" has no denominator. |
| **Per-instance selector control** (depth-≤3 tree on map features → algorithm) | The reviewer-killer for any selection paper. The proposal pre-registered it; never run. |
| **Multi-seed for v2** | `multi_seed_run` ([instrument.py:169](../genesis/instrument.py#L169)) is wired to v1's `train_run`. Every v2 number is **n = 1, no CI**. |
| **Ablations as scripts** | fog/terrain on-off exist only as ad-hoc run directories, not regenerable. |
| **Transfer (Exp C)** | `cfg.topologies` gives the holdout mechanism; never run for v2. |
| **Related work / positioning** | none written. |
| **Paper** | none. |
| **Doc integrity** | `README.md` + `RESUME.md` assert the selection result that 1.1 falsifies; `bench.py` still benchmarks v1. |

---

## Part 3 — Why it isn't tier-1, and what would make it tier-1

### 3.1 The three reasons it fails today, in order of severity

**R1 — With fog off, the decision is one-shot and full-information.** Look at the map, pick an
algorithm, run it: that is per-instance algorithm selection, mature since SATzilla (2008). RL adds
no capability the framework lacks. (Measured in §5.2: a depth-2 tree recovers only 21–44 % of the
headroom, so the naive "a tree beats your RL" objection does *not* land — but see R2.)

**R2 — The effect size is 4–9 %, and that is the binding constraint.** Even a perfect oracle can
only claim the VBS–SBS gap. §5.1 sweeps eleven worlds and none exceeds +11.3 %. The bottleneck is
not the difficulty of the decision but the size of the prize.

**R3 — We removed the difficulty, three times, each for a locally good reason.**
- Fog turned **off** "to make selection learnable" → deleted the information asymmetry (1.3).
- Partial plans **discarded** (`plan_found` gate) → an expensive search that runs out of budget is
  pure loss, so thinking hard is never a good bet.
- Follow re-plans on a **wall** surprise but not a **terrain** surprise
  ([portfolio_env.py:147](../genesis/portfolio_env.py#L147)) → discovering rough ground never
  triggers a re-think, which is the one event that should change how hard you think.

Together these reduce a rich sequential problem to a one-shot full-information choice — i.e. R1.
**This is the problem in what we've done. It is not code quality or effort; it is that each fix
targeted the symptom (make it learn) instead of the disease (make the choice matter).**

### 3.2 The claim that *is* tier-1

Classical algorithm selection commits **once, up front, with full information**. The thing it
provably cannot do is **decide how hard to think, repeatedly, as information arrives** — and that is
precisely our regime, because under fog the right amount of compute *changes mid-episode*:

> Early, the map is mostly unknown, so any careful plan optimizes an imagined world and cheap greedy
> is rational. After sensing reveals real structure, a careful plan finally has something to
> optimize over and expensive search pays for itself.

Sharpen it with the project's actual original insight — **thinking and moving draw on the same
energy budget** (`PLAN_UNIT` and `FOLLOW_MOVE` debit one pool) — and the framing becomes:

> **Embodied metareasoning: when computation and actuation compete for one budget under partial
> observability, how should an agent allocate thought — and does RL find it?**

That is distinct from algorithm selection (one-shot, full-information), from anytime control
(Hansen & Zilberstein — no physical budget, no active perception), and from rational metareasoning
(Russell & Wefald; Lieder & Griffiths — no embodied cost coupling). The wedge is the *joint* budget
plus *information acquired by acting*.

**And we are two-thirds of the way there already:** the fog agent demonstrably does adaptive
information purchase (1.3) and pervasive re-planning (10.4/episode). The missing third — choosing
*how hard* to think — is blocked by exactly the three decisions in R3.

**Headline metric changes** from "does A\*-share correlate with roughness" (a static-selection
question, and the wrong one) to: **does the controller beat the best fixed policy (VBS over fixed
algorithm + sensing schedules) under fog, and is the excess attributable to state-dependent compute
allocation?** Exceeding VBS is a capability no portfolio member has — the redesign proposal named
this as the upside and then engineered it away.

### 3.3 Honest odds
Executed well: tier-1 main track ≈ 30–40 %. The same harness also produces a phase-diagram result
(VBS–SBS gap as order parameter over budget × observability × cost-heterogeneity) that is publishable
at TMLR / NeurIPS D&B regardless — so the tier-1 attempt costs ~3 weeks of environment work on top
of infrastructure needed either way. Nothing is wasted if it misses.

---

## Part 4 — Plan

### Phase 0 — The headroom meter (2–3 days). Required by every path.
New `genesis/experiments/` package; reuses `best_first`/`follow_route`
([portfolio.py](../genesis/portfolio.py)) and `reset_v2`/`step_v2`
([portfolio_env.py](../genesis/portfolio_env.py)) — no new search code.
- **`baselines.py`** — each fixed policy rolled out *through the real env* (identical energy/fog
  accounting), plus VBS, SBS, random selector. **Failures charged at `b0`**, so no selection bias
  (the "A\* mean 181.6" above is measured only over the 36 % it solves and is not reportable as-is).
- **`headroom.py`** — the 2-minute instrument: given an `EnvConfig`, print per-algorithm completion,
  VBS choice distribution, and the **VBS–SBS gap**.
- **`selection.py`** — promote the three analyses above into the repo (action shares, correlations,
  solved/failed split, adaptive-sensing test) plus the **decision-tree per-instance-selector control**.
- Tests: VBS ≤ every SBS; a hand-made map where A\* provably beats greedy is picked by VBS.

**Pre-registered gate: train nothing until a config shows VBS–SBS gap > 20 %.** This replaces the
old loop (change env → train 8 h → learn nothing) with a minutes-long measurement.

### Phase 1 — Restore the difficulty (1–2 weeks). Five small, localized edits.
Ordered cheapest-first, each validated by `headroom.py` before the next:
1. **Fog back ON.** It is the source of the asymmetry and of the only emergent result we have.
2. **Anytime plans** — drop `plan_found` from the Follow mask
   ([portfolio_env.py:194](../genesis/portfolio_env.py#L194)); follow the partial route toward the
   best-`f` cell reached. Makes compute↔quality a continuous dial instead of a coin flip.
3. **Terrain surprise triggers re-plan** — extend the wall-only `surprise` at
   [portfolio_env.py:147](../genesis/portfolio_env.py#L147) to fire when a walked cell's true terrain
   exceeds what the plan assumed. This is the information→re-think link, ~3 lines.
4. **Weighted-A\*(ε) replaces Dijkstra** — one line in `_priority`
   ([portfolio.py:59](../genesis/portfolio.py#L59)): `f = g + ε·h`, at 2–3 ε values. Dijkstra wins
   0 % by construction; weighted A\* gives a genuine tunable frontier whose best ε varies per map.
5. **Plan budget becomes an action** (think-cheap vs think-hard) instead of the fixed
   `plan_budget` constant ([portfolio_env.py:77](../genesis/portfolio_env.py#L77)) — makes "how hard
   to think" an explicit choice rather than an imposed constant.

Then retrain from scratch (the cfg fingerprint guard will force it), ≥2000 updates.

### Phase 2 — Rigor (2–3 weeks)
- Generalize `multi_seed_run` to `train_v2`; headline configs × 5 seeds, ablations × 3, mean ± 95 % CI.
- Ablation scripts: fog on/off, terrain on/off, anytime on/off, budget-as-action on/off, portfolio size.
- Held-out topology transfer via `cfg.topologies`.
- Fix `bench.py` to benchmark v2; correct `README.md` + `RESUME.md` to the measurements above
  (they currently publish a falsified claim).

### Phase 3 — Paper (3–4 weeks)
Related work first — it fixes the framing: algorithm selection (SATzilla, ASlib), rational
metareasoning (Russell & Wefald; Lieder & Griffiths), anytime control (Hansen & Zilberstein),
Neural A\* / learned heuristics, UED. Then figures, generated only by Phase 2 scripts.

---

## Verification
- `JAX_PLATFORMS=cpu python -m pytest -q` stays green (125 pass as of this audit).
- `python -m genesis.experiments.headroom` prints the VBS–SBS gap for a config in < 5 min.
- `python -m genesis.experiments.baselines --ckpt runs/<tag>/ckpt` reproduces Part 1.2 with failures
  charged at `b0`, and places the trained agent on the same axis.
- `python -m genesis.experiments.selection --ckpt runs/<tag>/ckpt` reproduces Parts 1.1 and 1.3,
  including the adaptive-sensing correlation and the decision-tree control.
- Gate before any retrain: measured VBS–SBS gap > 20 %.
- Phase 1 success criterion: the trained controller **exceeds VBS over fixed policies** under fog,
  with plan-expense varying with `frac_known` *within* episodes.

---

## Part 5 — Phase 0 executed (same day): the gate says config tuning cannot rescue selection

The measurement layer of Part 4 is built, tested (7 new tests) and run. Results below; all
reproducible with `python -m genesis.experiments.headroom --sweep` and
`python -m genesis.experiments.selection`.

### 5.1 Headroom sweep — 11 candidate worlds at 64×64, none clears the gate

Penalized cost (unsolved maps charged `b0`), 64 maps per world, ~55 s each:

| world | VBS−SBS headroom | SBS | VBS picks A\* / Dijkstra / Greedy |
|---|---|---|---|
| **loose budget (b0 × 2)** | **+11.3 %** | greedy | 59 / **0** / 41 % |
| fog OFF | +9.9 % | greedy | 48 / **0** / 52 % |
| terrain_cost 2 (mild) | +8.3 % | astar | 59 / **0** / 41 % |
| terrain_block 24 | +5.8 % | astar | 70 / **0** / 30 % |
| comb traps only | +5.5 % | greedy | 61 / **0** / 39 % |
| **baseline (as trained)** | **+5.5 %** | greedy | 64 / **0** / 36 % |
| bimodal walls (≤0.35) | +5.4 % | greedy | 61 / **0** / 39 % |
| tight budget (b0 × 0.6) | +2.6 % | astar | 75 / **0** / 25 % |
| mazes only | +2.2 % | astar | 83 / **0** / 17 % |
| terrain_cost 24 (severe) | +1.1 % | astar | 81 / **0** / 19 % |
| always rough (0.5–0.6) | +0.6 % | greedy | 72 / **0** / 28 % |

**No knob reaches the 20 % gate.** Three findings, two of which contradict assumptions written into
`CLAUDE.md`:

1. **A looser budget creates MORE headroom, not less** (+11.3 % at b0×2 vs +2.6 % at b0×0.6). The
   locked assumption was "the budget must BIND: b0 tuned so full Dijkstra isn't always affordable."
   That is backwards — when the budget is tight, nothing but cheap greedy is affordable, so *there is
   no choice to make*. Tightening the budget removed the decision it was supposed to create.
2. **Fog roughly halves the headroom** (+5.5 % on vs +9.9 % off), confirming the mechanism: a plan
   over a mostly-unknown map is a plan over an imagined flat world, where A\* and greedy return the
   same route. So the regime with the *interesting behaviour* is the regime with the *least*
   selection signal — the central tension, now quantified rather than argued.
3. **Dijkstra wins 0 % of maps in all 11 worlds.** Not a tuning artefact: with an admissible
   Manhattan `h` and terrain ≥ 1, A\* provably never expands more for the same optimal answer. One
   third of the portfolio is dead by construction.

### 5.2 Decision-tree control — the prize is too small for anyone to win

Depth-≤2 tree on (roughness, clutter, goal\_dist), scored by **deployed cost**, 192 maps:

| world | SBS | tree | VBS | headroom | captured by the tree |
|---|---|---|---|---|---|
| fog ON (as trained) | 257.9 | 253.2 | 247.1 | +4.4 % | 44 % |
| fog OFF | 196.5 | 193.2 | 180.5 | +8.9 % | 21 % |
| loose budget | 390.6 | 381.5 | 358.9 | +8.8 % | 29 % |

The tree captures only 21–44 %, so per-instance selection here is **not** trivially solvable — the
naive "a decision tree beats your RL" objection does not land. But that is cold comfort: the entire
prize is 4–9 %, and even a perfect oracle cannot claim more. The fitted trees are also visibly
degenerate (the fog-OFF tree splits `clutter` at 0.531 and then again at 0.523 — a near-duplicate
split, the signature of a feature space with almost no structure to find).

**The bottleneck is not the difficulty of the decision. It is the size of the prize.**

### 5.3 What this settles

- **Selection is the wrong axis, and no configuration of this world makes it the right one.** Phase 1
  must be structural (anytime partial plans, Weighted-A\*(ε), plan budget as an action), not a knob.
- **The budget should be loosened, not tightened** — reversing a locked decision, on evidence.
- **Fog must stay ON** despite costing selection headroom, because it is the only regime where the
  system produced emergent resource-rational behaviour (adaptive sensing, continuous re-planning).
- Accordingly the thesis moves off "which algorithm to deploy" and onto **how much to think, and
  when** — the embodied-metareasoning framing of §3.2, where fog is an asset rather than a tax.

**Revised Phase 1 gate:** measure headroom on the *anytime* action space (partial plans usable,
Weighted-A\*(ε), think-cheap vs think-hard), with `b0` loosened per finding 1. If that still fails
the 20 % gate, the negative result is the paper — and Parts 1 and 5 already contain most of it.
