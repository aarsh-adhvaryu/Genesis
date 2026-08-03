# GENESIS — Resume / Handoff

> One-page "where are we, what's next" so any session can continue without re-deriving context.
> Deep design history lives in `CLAUDE.md`; this is the fast path.

## TL;DR (state as of the fog-off warm-start run)
The project runs, is tested (125 tests green), and is on GitHub. The **current live experiment**
is the make-or-break one for the paper: does the controller pick **A\* on clean maps / Greedy on
rough maps** (context-dependent algorithm selection) when terrain is fully observable? Early signal
(≤220 iters) is promising — A\* usage inverted from 0.3% (fog) to 4.5% (no-fog) and now *exceeds*
greedy — but the decisive metric (roughness ↔ A\*-share correlation) has not been measured on the
finished run yet.

## What GENESIS v2 is (in one breath)
A PPO **controller** picks among **complete, budget-capped search algorithms** (Plan-A\*,
Plan-Dijkstra, Plan-Greedy) + **Follow** (walk the route) + **Sense** + **Idle**, on 128×128 grids
with weighted terrain and a finite energy budget. Thesis: under a joint **compute + physical**
budget it learns *which search algorithm to deploy per map* — approaching the per-map Virtual Best
Solver. (v1 was 13 sub-algorithmic atoms + PAIRED; abandoned after it collapsed — see CLAUDE.md.)

## The results so far (honest)
| run | success | selection? | takeaway |
|---|---|---|---|
| v1 (13 atoms + PAIRED, 1500) | ~55% | none (memory ~0%) | atoms don't compose; degenerate collapse on traps |
| v2 fog, 6000 iters | **76%** | **NO** (A\* 0.3%, roughness↔A\* corr −0.05) | fog hides terrain ⇒ planner sees a flat world ⇒ A\* strictly dominated |
| v2 **no-fog warm-start** (live) | ~80–85% | **early YES** (A\* 4.5% > greedy 3.3%) | full visibility makes A\* worth its expansions; correlation TBD |

**Key mechanistic finding:** under fog, `_known_terrain` = true-cost-where-sensed / 1.0-where-unknown,
so a plan over a mostly-unknown map is over a *flat* world → A\* and Greedy return ~the same route and
A\* just costs more. Removing fog is what makes selection *learnable*. (Measured at 128, fog off:
CLEAN Greedy 178.6 vs A\* 116.0 → A\* wins; ROUGH A\* exceeds the 1024-expansion budget → Greedy wins.
So expect A\*-on-clean / Greedy-on-rough, i.e. a *negative* roughness↔A\*-share correlation.)

## Controls / ablations already banked (in `runs/`, gitignored — keep local backups)
- `runs/v2_128_noterrain_1000` — uniform costs, 66%, **no selection** (the terrain-off control).
- `runs/v2_128` — fog-on, 6000 iters, 76%, **no selection** (the fog-on control).
- `runs/v2_128_nofog` — fog-off warm-start (the candidate positive result).

## NEXT ACTIONS (in priority order)
1. **When the no-fog run finishes: measure the correlation.** Run
   `/tmp/.../analyze_selection.py` (per-map-class A\*/greedy split + roughness↔A\*-share correlation).
   `|corr| > 0.3` = context-dependent selection = the **positive result** the paper needs.
2. **Build baselines + VBS** — each algorithm alone under identical energy accounting, + the per-map
   oracle. No training; ~1 day. Converts "A\* is 4.5%" into "agent reaches X% of the oracle." This is
   REQUIRED for any venue and is the paper's headline measurement.
3. **Freeze the environment**, then **multi-seed (≥3)** the headline configs (fog-on, fog-off,
   terrain-off) via `instrument.multi_seed_run`. Stop redesigning the substrate.
4. **Related-work survey** (algorithm portfolios / SATzilla, neural A\* / learned heuristics, UED) to
   position the wedge: *learned algorithm selection under a joint compute+physical budget*.
5. Optional: Robust PLR (the #1 UED reviewer ask); composition-forcing eval maps.

## Publication read (calibrated)
- Workshop (RL / negative-results): ~50% as-is, 70–80% with a writeup.
- TMLR / NeurIPS D&B: ~30–45% with baselines+VBS+multi-seed.
- Tier-1 main track: ~10% as-is; ~30–40% IF the no-fog run yields a real selection correlation
  (positive result) alongside the fog-on mechanistic negative (when-it-fails). That pairing —
  "selection emerges only when terrain is observable, and provably can't under fog" — is the strong paper.
- **The single number that moves the estimate: the roughness↔A\*-share correlation on the finished no-fog run.**

## How to run (one command each)
```bash
# train (fog off, warm-started; resumes if it reboots; guard auto-starts-fresh on a config change)
GENESIS_SIZE=128 GENESIS_ENVS=32 GENESIS_UPD=2000 GENESIS_FOG=0 \
GENESIS_WARM=runs/v2_128/ckpt XLA_PYTHON_CLIENT_PREALLOCATE=false python -m genesis.train_v2
# watch
python -m genesis.watch runs/v2_128_nofog/ckpt --fog     # -> http://localhost:8000
# tests
JAX_PLATFORMS=cpu python -m pytest -q
```

## Environment gotchas (learned the hard way)
- **WSL was OOM-killing the VM during XLA compile of the 128×128 scan** (not a GPU/power fault).
  Fixed via `C:\Users\<you>\.wslconfig`: `memory=24GB`, `swap=16GB`, `processors=16`; `wsl --shutdown`.
- Warm-start (`GENESIS_WARM`) carries weights+normalizer across an env change; `resume` refuses to
  cross a config change (fingerprint guard) so you don't silently continue an incompatible agent.
- Commit often — an earlier hard reboot zeroed a git object (recovered).
