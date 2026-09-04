# GENESIS — Resume / Handoff

> One-page "where are we, what's next" so any session can continue without re-deriving context.
> Deep design history lives in `CLAUDE.md`. The current diagnosis and plan live in
> [`Audit_and_Tier1_Plan_2026-08.md`](Audit_and_Tier1_Plan_2026-08.md) — read that second.

## TL;DR (2026-08-18)
The system works and is tested (132 tests). **The scientific bet has been measured and it failed,
and we now know exactly why.** The controller was asked to choose among search algorithms in a world
where the choice is worth almost nothing. The project is not stuck on training — it is stuck on
having built an environment that does not reward the behaviour we wanted.

The response is a **measurement layer** (`genesis/experiments/`) that answers "how much is there to
win here?" in minutes, with no learned policy in the loop, so environment design stops being an
8-hour gamble. **Do not train again until the headroom gate passes.**

## What GENESIS v2 is (in one breath)
A PPO **controller** picks among **complete, budget-capped search algorithms** (Plan-A\*, Dijkstra,
Greedy) + **Follow** (walk the route) + **Sense** + **Idle**, on 128×128 grids with weighted terrain,
a finite energy budget, and fog of war. Planning and moving debit the **same** energy pool. (v1 was
13 sub-algorithmic atoms + PAIRED; superseded — see `CLAUDE.md`.)

## The results, honestly (all re-measured 2026-08-18)

| run | success | selection? | takeaway |
|---|---|---|---|
| v1 (13 atoms + PAIRED, 1500) | ~55 % | none | atoms don't compose; degenerate collapse on traps |
| **v2 fog ON, 6000 it** (`runs/v2_128`) | **71.1 %** | **no** (A\* 0.6 %, Dijkstra 0.0 %) | but Idle 5.0 %, Sense 20.3 % and **adaptive**, 10.4 re-plans/episode |
| **v2 fog OFF, 1000 it** (`runs/v2_128_nofog`) | **81.6 %** | **no** (corr = **+0.109**, threshold was 0.3) | Idle **53.9 %**, Sense 0 %, ~2.4 re-plans/ep |
| terrain OFF control (`runs/v2_128_noterrain_1000`) | 66 % | none | uniform costs ⇒ nothing to select on |

**Three findings that reframe the project:**
1. **No algorithm selection in either regime.** The pre-registered test (`|corr| > 0.3`) fails at
   +0.109. The previous "early YES, A\* 4.5 % > greedy 3.3 %" reading was taken at ~220 updates; by
   1000 updates A\* (3.1 %) and greedy (3.8 %) are level and both marginal.
2. **There is nothing to select.** Perfect per-map selection is worth only a few percent, Dijkstra is
   *provably dominated* (admissible Manhattan `h` + terrain ≥ 1 ⇒ A\* never expands more) and wins
   0 % of maps, and the agent already sits ~3 points below the ceiling of its own tools.
3. **Turning fog off was the mistake.** It bought +10 points of success and destroyed every
   interesting behaviour: adaptive sensing (6.5 % on open maps → 27.6 % on cluttered, corr +0.281)
   and pervasive re-planning both exist **only** under fog. We optimised raw success and it walked us
   out of the regime where the paper lives.

## The measurement layer (new, `genesis/experiments/`)
```bash
python -m genesis.experiments.headroom               # gate: VBS-SBS gap for the training config
python -m genesis.experiments.headroom --sweep       # which env knobs CREATE a decision worth making
python -m genesis.experiments.selection --ckpt runs/v2_128/ckpt   # what the agent does + tree control
```
- **`baselines.py`** — each algorithm deployed alone through the real `step_v2` (identical fog,
  terrain, revisit and mask accounting), plus **SBS** and the per-map **VBS oracle**. Unsolved maps
  are charged the full budget `b0` (ASlib/PAR convention) so a policy can't look cheap by solving
  only easy maps.
- **`headroom.py`** — the **pre-registered gate: do not retrain until VBS−SBS > 20 %.**
- **`selection.py`** — agent behaviour analysis, plus the falsification a reviewer asks for first:
  can a **depth-≤2 decision tree** on cheap map features capture the headroom? If yes, per-instance
  selection here is trivial and RL cannot claim credit.

## NEXT ACTIONS (in priority order)
1. **Run the gate.** `python -m genesis.experiments.headroom --sweep`. If no config knob clears
   20 %, headroom needs *structural* change, not tuning.
2. **Phase 1 — restore the difficulty** (five small, localised edits; see the audit doc §4):
   fog back ON; **anytime partial plans** (drop the `plan_found` gate on Follow); **terrain surprise
   triggers a re-plan**; **Weighted-A\*(ε) replaces Dijkstra**; **plan budget becomes an action**.
   Re-measure headroom after each. Train only when the gate passes.
3. **Phase 2 — rigor**: multi-seed for `train_v2` (currently v1-only ⇒ every v2 number is n = 1),
   ablation scripts, held-out topology transfer, fix `bench.py` (still benchmarks v1).
4. **Phase 3 — paper.** Related work first; it fixes the framing.

## The framing that makes this tier-1
Not "algorithm selection" (one-shot, full-information, solved since SATzilla 2008 — a decision tree
does it). Instead: **embodied metareasoning — when thinking and moving draw on one budget under
partial observability, how should an agent allocate thought?** The right amount of compute *changes
mid-episode* as sensing reveals structure, which no fixed algorithm and no one-shot selector can do.
**We are two-thirds there already** — adaptive sensing and pervasive re-planning both exist under
fog. The missing third is choosing *how hard* to think, and it is blocked by exactly the three
decisions Phase 1 reverses.

## How to run
```bash
source .venv/bin/activate
JAX_PLATFORMS=cpu python -m pytest -q                        # 132 tests
GENESIS_SIZE=128 GENESIS_ENVS=32 GENESIS_UPD=2000 \
XLA_PYTHON_CLIENT_PREALLOCATE=false python -m genesis.train_v2    # fog ON by default
python -m genesis.watch runs/v2_128/ckpt --fog               # -> http://localhost:8000
```

## Environment gotchas (learned the hard way)
- **WSL was OOM-killing the VM during XLA compile of the 128×128 scan** (not a GPU/power fault).
  Fixed via `C:\Users\<you>\.wslconfig`: `memory=24GB`, `swap=16GB`, `processors=16`; `wsl --shutdown`.
- Warm-start (`GENESIS_WARM`) carries weights + normalizer across an env change; `resume` refuses to
  cross a config change (fingerprint guard).
- Commit often — an earlier hard reboot zeroed a git object (recovered).
