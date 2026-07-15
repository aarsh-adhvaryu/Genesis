# GENESIS v2 — Algorithm-Portfolio Redesign (proposal)

**Status:** proposal for user review (2026-07-15). Triggered by a diagnostic: training the 13-atom
controller on composition-forcing (comb) maps collapsed it into A*-Expand-spam (98% of steps,
2% moving) — it *searched but never executed*. Root cause = the sub-algorithmic split between
"expand one node" (P3) and "walk the route" (P11) is brittle, especially under fog. User's redirection:
give the model **complete search algorithms** to choose among (different maps favor different ones),
plus one **walk-the-route** command, at a **map scale large enough that the choice matters**, and see
if the learned orchestrator **approaches/【beats】 any single fixed algorithm** under budget.

---

## 1. The shift

| | v1 (current) | v2 (proposed) |
|---|---|---|
| Search unit | sub-algorithmic atom (P3 = one A* expansion; agent doesn't move) | **complete algorithm** (Plan-A*, Plan-Dijkstra, … each returns a full route over the known map, capped by a compute budget) |
| Execute | separate P11 Commit (fragile handoff) | one **Follow** primitive walks the current route, re-planning on surprise |
| Thesis | "compose atoms into a novel procedure" (collapsed in practice) | **"learn to select/switch among search algorithms under a joint compute+physical budget, matching or beating the per-map best"** |
| Map scale | 32×32 (algorithms ~equivalent → no interesting choice) | **large enough that algorithms trade off** (budget can't afford full optimal search) |

The energy budget stops being a side-constraint and becomes the **central mechanism**: it is the
"compute" that distinguishes a cheap greedy search from an expensive optimal one.

## 2. Proposed action space (portfolio + execute + support)

Search / **Plan** primitives — each runs a *complete* search over the KNOWN map (unknown = passable,
optimistic), to the goal, **bounded by a per-call compute budget** `C` (expansions), and stores the
resulting route. They differ in the expansion↔quality tradeoff, so different maps favor different ones:

1. **Plan-A\*** — f = g + h (Manhattan). Fast when the heuristic is honest; misled by traps.
2. **Plan-Dijkstra / UCS** — f = g only. Optimal, heuristic-agnostic; wins where A\*'s heuristic lies (traps, detours). Costs more expansions.
3. **Plan-Greedy** — f = h only. Cheapest, roughest; wins under a tight budget on easy maps.
4. **Plan-RRT** — random frontier growth; wins for exploration in mostly-unknown space.
5. *(optional)* **Plan-WeightedA\*(ε)** — tunable speed/quality knob.

Execute:

6. **Follow** — walk the stored route up to K steps; stop + flag on collision/surprise (a wall where
   the plan assumed open) so the controller knows to re-plan.

Support (kept from v1):

7. **Sense** (fog reveal / P8), 8. **Explore** (step toward the nearest unknown frontier when no
   good route exists), 9. **Idle**. Memory (bookmark/backtrack) becomes *optional* — likely folded
   into re-planning; decide during design.

Net: ~8–10 primitives, each meaningful, no "free non-committal" atom to hide in (every Plan **pays**
compute and every Follow **moves**).

## 3. Why bigger maps — and the feasibility ceiling

- At 32×32, Plan-A\* to completion costs ~hundreds of expansions out of a 300 budget — trivially
  affordable, always optimal ⇒ **no reason to ever pick anything else**. The portfolio question is
  vacuous at small scale.
- The choice becomes real only when the budget **cannot** afford a full optimal search, i.e. when
  `optimal-expansions ≫ budget`. That needs a large map (path lengths in the hundreds).
- **Cost ceiling:** the solvability generator (`flood_fill_reachable`) is a fixed H·W-iteration
  dilation, ~O((H·W)²) per map. Rough GPU feasibility: ~96–128 per side is fine; 256+ needs a smarter
  generator (frontier-BFS, or solvable-by-construction carving that needs no full flood-fill).
- **Proposed:** target **96×96 or 128×128** for v2; treat 256+ as a later generator-engineering task.
  Re-tune `max_steps`, `b0`, and per-expansion costs so the budget bites (full Dijkstra unaffordable,
  greedy affordable) — this tuning IS the experiment.

## 4. How we measure "beats all the options" — honestly

- Define the **portfolio baselines**: each fixed algorithm run alone under the SAME energy accounting.
- Define the **Virtual Best Solver (VBS)** = an oracle that, per map, picks the best-performing single
  algorithm. No fixed algorithm reaches VBS (each loses on some map class).
- **Guaranteed-interesting result:** the learned controller **approaches VBS** — i.e. it *selects*
  the right algorithm per map without being told which — which every fixed algorithm provably cannot.
- **Upside ("better than all options"):** the controller **exceeds VBS** by doing something no single
  listed algorithm does — e.g. switch algorithms mid-episode, or plan-cheaply-then-refine — under
  fog/budget. Achievable only because partial-info+budget makes every fixed algorithm sub-optimal.
- This reframes the venue pitch around **learned algorithm selection under a joint compute+physical
  budget with partial information** — novel, and squarely the Google-Maps analogy (route → follow →
  reroute), which the user independently arrived at twice.

## 5. Reused vs. rebuilt

- **Reused (most of the system):** JAX env core, PPO stack, PAIRED + curriculum, energy budget, fog,
  normalizer, checkpoint/instrument, multi-seed, the live dashboard.
- **Rebuilt:** the primitive layer (portfolio of complete searches + Follow, each JAX-native and
  budget-capped — the A\*/Dijkstra/greedy/RRT kernels share one best-first-search skeleton with a
  swappable priority key, so it's one generic kernel, not five); map generator scaled up; obs must
  carry the current route summary + last-plan algorithm + budget; reward/energy retuned so the budget
  binds. Thesis/README/paper framing updated to algorithm-selection.

## 6. Open decisions (for the user, before implementation)

1. **Map size:** 96×96 vs 128×128 for v2 (feasibility vs. how hard the budget bites). *Rec: start 96.*
2. **Portfolio membership:** which algorithms in v1 of the portfolio (A\*/Dijkstra/Greedy/RRT minimal;
   add Weighted-A\* / BFS later?). *Rec: the 4 minimal.*
3. **Keep memory primitives?** Fold backtracking into re-planning, or keep bookmark/backtrack as
   separate atoms for maps with loops? *Rec: drop for v2, revisit if loops demand it.*
4. **Scope:** is this a redesign of GENESIS (same paper, evolved) or explicitly "GENESIS v2 / the
   Google-Maps paper"? Affects how we frame prior results. *Rec: same project, evolved framing.*
5. **Migration:** build v2 primitives on a branch and keep v1 runnable, or replace in place?
   *Rec: new `portfolio.py`, keep v1 primitives importable for comparison/ablation.*

## 7. Risk register (honest)

- **Field crowding:** "learned algorithm selection" and "neural search" are active areas; our novel
  wedge is *joint compute+physical budget + partial info + adversarial curriculum at scale*. Must cite
  and differentiate (algorithm portfolios / SATzilla, learned heuristics, neural A\*).
- **"Beat VBS" may not land** — mitigated by the framing (approach-VBS is already publishable; beat is
  upside), same de-risking as before (D&B / TMLR fallback).
- **Scaling cost** — 96–128 chosen to stay feasible; bigger is future work.
- **Retuning burden** — making the budget bite correctly at scale is real experimental work, not a
  config flip.
