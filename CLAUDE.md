# CLAUDE.md — Project GENESIS working brief

> Read this first every session. Full design specs: `GENESIS_Preparation_Roadmap_v2.md`
> (authoritative reference) and `Project_GENESIS_Research_Proposal_v2.md` (the paper).
> **Current-stage plan (publication roadmap, audited 2026-07-08):**
> `~/.claude/plans/go-through-the-project-precious-bengio.md` — full repo audit, venue call
> (commit ICML 2027, ICLR 2027 as week-6-gated stretch; NeurIPS D&B / TMLR de-risk), the
> "resource-rational search" reframing, and the 4-phase execution plan (env gaps -> PAIRED+PLR ->
> Experiments A-E -> paper).

## What GENESIS is (one paragraph)
A search-**algorithm-discovery** project. A PPO **controller** (not a player) orchestrates 13 atomic
search primitives under a finite energy budget and a PAIRED adversarial curriculum. The bet: under
resource pressure + adversarial environments it composes stable, transferable search **procedures**.
Proof = zero-shot transfer to unseen environment configs. The model orchestrates search; it does not
navigate. Do NOT introduce 3D, PyTorch in the core loop, or a two-player simplification of PAIRED.

## Where things live (IMPORTANT)
- **Code lives in WSL2 at `~/Genesis`** (Ubuntu-24.04). NOT on `/mnt/d`. Drive it via `wsl.exe -- bash -lc '...'`
  or open the folder in VSCode WSL remote. Activate venv: `source ~/Genesis/.venv/bin/activate`.
- This Windows folder `d:\genesis` holds the design docs + `setup_wsl.sh` + this file. Docs get
  imported into `~/Genesis/docs/` during scaffolding.
- GitHub remote: `https://github.com/aarsh-adhvaryu/Genesis.git`.

## Verified environment facts (2026-05-27)
- GPU visible in WSL: **RTX 5070 Ti, compute_cap 12.0 (sm_120, Blackwell), 12 GB, driver 595.79**.
- Ubuntu 24.04.4, **native Python 3.12.3**, python3-venv + pip present.
- Host CUDA toolkit is 13.1 but **irrelevant**: `jax[cuda12]` bundles its own CUDA-12 libs; only the
  driver matters. GPU smoke test is the arbiter for sm_120.

## Locked decisions (do not silently change)
| Topic | Decision |
|---|---|
| Runtime | WSL2 Ubuntu-24.04, **native Python 3.12** venv (fall back to 3.11 only if a dep breaks) |
| Stack | JAX (`jax[cuda12]`), Equinox, Optax, Distrax, chex. **No PyTorch/TF in core loop** (only if genuine necessity + GPU). PureJaxRL patterns; clone is an external reference at `~/refs/purejaxrl`, never vendored. |
| `SearchState` | `chex.dataclass`, H/W static via `EnvConfig` |
| `reset()` solvability | Fixed-iter **BFS flood-fill** from goal → reachable mask → sample agent from it (`lax.fori_loop`, H·W iters). Same kernel reused later as P3's inner loop. |
| Grid generation | **Parameterized** `reset(key, params)` — domain-randomized now, adversary-driven in Stage 6. Grids must be solvable, never just random. |
| Stage 1 `step()` | **Minimal motor** (4-dir + collision + goal check + minimal obs). Action→effect isolated in `apply_action(state, action)` so Stage 3 extends it to 13 primitives without touching the loop. |
| Grid size | default **32×32**, configurable |

## FIRST PRIORITY — get to "RL is learning and we watch it" ASAP
The north star is a **thin end-to-end vertical slice that trains and is observable**: a runnable
loop where a (minimal) PPO controller acts in the (minimal) env and we can WATCH a learning signal
(reward/success-rate rising on simple maps). Reaching that watchable loop beats polishing any single
unit. Everything below is "develop *toward* that slice." Build the slice narrow but real, confirm it
learns, THEN thicken (more primitives, full obs, energy budget, PAIRED).
- Slice path: minimal env (reset/step/obs) → minimal action interface → minimal PPO (PureJaxRL
  pattern, MLP) → train on easy random maps → **watch reward climb**. Keep each piece as small as
  possible; correctness over completeness; no premature features.
- Still honor the locked decisions, math-first habit, and JAX-native rules below — just aim them at
  the slice. When a "nice to have" would delay the watchable loop, defer it and note it.

## Current status / where to start
- [x] Plan approved. [x] GPU + toolchain verified. [x] **Foundations run** (venv, `GPU OK`, 2026-06-21).
- [x] **Stage 1 env core complete & tested:** `config`, `state`, `generate` (BFS flood-fill,
  0/2000 unsolvable vs independent BFS), `env` (reset/step/obs), 13 pytest tests, `bench` (1024
  envs -> 4.8M steps/sec). GPU calib `XLA_PYTHON_CLIENT_PREALLOCATE=false` (WSL/WDDM).
- [x] **WATCHABLE SLICE ACHIEVED (2026-06-23):** `network` (MLP actor-critic), `rollout`+GAE,
  `ppo` (clipped loss), `train` driver, `render`. On 11x11 easy maps greedy success climbs
  **4.5% -> 73%** in ~32s/300 updates; curve + trajectory saved to `runs/` (gitignored).
- [x] **Thicken #1 (scale):** PPO scales to 32x32 (success 0.8%->43%/325 upd; slower = sparse reward,
  motivates curriculum). [x] **#3 (budget+cost):** `energy` in state, dynamic cost base*(1+visit),
  exhaustion ends episode, `lambda_budget` reward (=0 default), `action_costs`. Slice still learns.
- [x] **#2 foundation (FACTORED action, Option 1):** action = (primitive 13-way, direction 4-way);
  two-head `ActorCritic`; budget `action_mask` (P0 always legal); obs gains budget ratio.
- [x] **#2 memory primitives P6/P7/P9:** `SearchState` gains FIFO ring `memory_buffer` (K=16) +
  `mem_head/mem_count/mem_cursor`; P6 write, P7 read-cursor (advances which waypoint is surfaced),
  P9 backtrack=teleport to cursor-selected waypoint; obs surfaces selected waypoint (rel+flag).
  (P7 semantics = read-cursor is OUR interpretation of "retrieve"; flag if you want plain newest-read.)
- [x] **#2 P2 wall-follow:** `SearchState.heading` (0..3); right-hand rule (try right/straight/left/
  back, first open; updates heading); turn tables `_RIGHT/_LEFT/_BACK`. Slice 2.1%->94.1%.
- [x] **#2 P12 subgoal (direction-strided):** `goal_stack`+`goal_depth`; P12 pushes
  subgoal=clip(agent+stride*DELTAS[dir]); `state.current_target()`=top subgoal else goal; P5+obs
  retarget; reaching subgoal pops it. Slice 1.6%->94.7%.
- [x] **#2 P3/P4 frontier (abstract, Option B for discovery):** `SearchState` gains `frontier/
  visited/g_cost` (H,W), seeded at agent. P3=A* best-first (pop min f=g+h, relax neighbors), P4=RRT
  (pop random frontier cell). Agent does NOT move (sub-algorithmic atoms, so composition is needed —
  not "A* as one action"). P4 consumes `state.key`. obs gains `goal_found` flag. cost 3 each.
  Implemented now: P0,P1,P2,P3,P4,P5,P6,P7,P9,P12 (10/13). Slice 0.2%->94.3%. 36 tests.
- [x] **Publication audit (2026-07-08):** full repo audit + tier-1 assessment done — see the plan
  file in the header. Verdict: foundation solid (~35% of paper system); blocking gaps = PAIRED,
  topology diversity (Exp C untestable with one topology type), experiment infra (logging/mining/
  baselines/checkpoints/seeds). Key reframe: sell "resource-rational search (compose vs select)",
  not "machine discovers algorithm". `bench.py` benchmarks the OLD 4-action motor — fix before
  quoting throughput.
- [x] **Phase A.1 topology generators (2026-07-10):** `GenParams` (chex.dataclass; the future
  adversary's action space) with families 0 random / 1 rooms / 2 maze + knobs (wall_density,
  n_rooms, door_prob, maze_bias, braid_p). Rooms = n×n grid, lines at floor(i*(size-1)/n), 1-cell
  door per boundary segment w.p. door_prob. Maze = **binary-tree** perfect maze (recursive division
  doesn't jit; one vectorized bitmap; carve up w.p. maze_bias else left) — tree property TESTED
  (E==F-1 + connected). Braid pass (all families) = dead end opens an eligible wall (wall at 1 step,
  free at 2) w.p. braid_p -> loops; border unbreachable by construction. `cfg.topologies` subset =
  Exp C holdout mechanism. `generate` splits key -> (k_params, k_build) so episode GenParams are
  re-derivable. Solvability invariant untouched (agent sampled from R*). 45 tests green; family
  previews in `runs/topology_*.png`.
- [x] **Phase A.2 fog of war + occupancy obs + P8 (2026-07-13):** `SearchState.known` (H,W) bool;
  opt-in `cfg.fog_enabled` (default OFF => known all-True, fully backward-compatible). Reveal =
  Chebyshev (square) disc, NO line-of-sight (`generate.reveal_disc`, vectorized). Passive per-step
  sensor radius 2; **P8 Sensor Burst** = radius-`burst_radius` reveal, flat cost 5, no move (P8 now
  IMPLEMENTED). Obs gains: fogged KxK patch (unknown -> −1), **9×9 egocentric occupancy crop**
  {−1 unknown,0 free,1 wall}, frac_known + goal_known scalars. **Goal = COMPASS** (rel_goal always
  in obs; fog hides walls, not goal direction — user decision). 55 tests green (+10 fog/P8). Fog
  slice learns 0.6%->~79% (200 upd, GPU) — `runs/fog_curve.png`.
- [x] **Phase A.3 P10 Scout + P11 Commit + fog-aware search (2026-07-13): ALL 13 PRIMITIVES LIVE.**
  **Search-under-fog decision = Option C + optimistic freespace** (user): reactive movers (P1/P2/P5)
  read the TRUE grid; abstract search (P3/P4/P10/P11) plans over the KNOWN map via
  `_search_passable = ¬(known ∧ wall)` — undiscovered cells assumed walkable (best hopeful route,
  discover walls on arrival). Fog off => reduces to grid!=WALL (backward-compatible); P3/P4 retrofit
  tested. **P11 Commit Path** = inner `lax.scan` (<=`cfg.commit_steps`=8) walking DISCOVERED
  (g_cost finite) + passable cells strictly closer to goal; stops on arrival / dead-end / exhaustion;
  per-step move cost; no-op without prior P3/P4 (enforces pairing). **P10 Scout Fork** = VIRTUAL
  greedy rollout (`cfg.scout_steps`=8) over the known map, agent doesn't move, flat cost 8; stores
  `state.scout_reached`/`scout_dist`, both surfaced in obs. 63 tests green (+8). Full-13 fog slice
  learns 4.1%->~80% (200 upd, GPU).
- [x] **Phase A.4 obs/PPO hygiene (2026-07-13):** primitive-history one-hot (13×`history_len`=16,
  recent-first) in obs via `state.prim_history` ring; hidden 64->**128** (`train_run(hidden=128)`);
  **LR linear anneal** (`make_optimizer(ppo, n_opt_steps)`); **value clipping** (PPO2, in `ppo_loss`);
  **running mean/std obs normalization** (`normalizer.py` RunningNorm, threaded through rollout/ppo/
  train/eval, folded post-rollout, saved with the net later); **`lambda_budget` enabled** in training
  cfgs (=time_penalty; config assert `lambda<=time_penalty` prevents idling reward-farm); `bench.py`
  now benchmarks `step_primitive` (all-13, incl. P10/P11 scans). 68 tests green (+5: normalizer, GAE,
  train-step smoke, history). NOTE: obs is much wider now (~600+ dims: +208 history +81 occ) — trains
  fine in the smoke; **user runs the real training** (`python -m genesis.train`) to confirm the curve.
- [x] **Phase A.5 instrumentation (2026-07-14):** new `genesis/instrument.py` — (1) **checkpointing**
  (`save/load_checkpoint`: `eqx.tree_serialise_leaves` net + `norm.npz` RunningNorm + `meta.json` with
  obs_dim/hidden/seed/update/env_cfg/ppo_cfg -> fully rebuildable skeleton); (2) **RunLogger**
  offline-first JSONL (`runs/<tag>/metrics.jsonl` + `config.json`) with an OPT-IN wandb mirror
  (`use_wandb=True`; degrades gracefully if pkg/login missing — user chose both local+flag);
  (3) **primitive-call logging** (`collect_primitive_episodes` -> per-step (prim,dir,done,reward)
  (T,N) over GREEDY episodes -> `save_primitive_log` compressed .npz = Exp B input); (4)
  **`multi_seed_run`** (train_run across seeds, per-seed ckpt + primitive-log, aggregate greedy
  success as mean±95% CI -> `aggregate.json` + `aggregate_curve.png`). `train_run` gained a
  duck-typed `logger=` param only (train.py stays decoupled from instrument.py). 74 tests green
  (+6: ckpt round-trip, logger, primitive-log, CI math, 2-seed multi_seed smoke).
- [x] **Phase B.0 flat 32×32 DR baseline FAILS + curriculum fix (2026-07-14):** flat DR at 32×32
  (all topos, fog) does NOT learn (~2% greedy, entropy stuck ~3.7, KL~0 = no gradient): goal too
  rarely reached to bootstrap. **Diagnosed reward trap:** `lambda_budget` (energy-preservation
  bonus) makes idling ~free, so when goal-reaching is unreliable the policy collapses to "do
  nothing" (success rises then collapses while entropy drops — seen on 32×32 open-room too). **Fix
  = `genesis/curriculum.py`** (threshold-gated difficulty curriculum, user-directed "start small,
  grow"): GROW THE MAP 11→16→24→32 (obs_size is grid-independent, so ONE net carries across rungs;
  only env step retraces), walls/topos/fog ramped, **`lambda_budget=0`** across the ladder (budget-
  preservation deferred to a later fine-tune phase — reach goals first, then do it cheaply).
  Graduate a rung at 75% greedy success (fixed eval maps/rung) or force-advance at 400-update cap;
  carries net+opt_state+norm across rungs; per-rung checkpoint + combined annotated curve. **RESULT:
  rung0 11×11 →91% (mastered), rung1 16×16+rooms →80% (mastered), rung2 24×24+maze →54% (capped),
  rung3 32×32 →47% (capped), rung4 32×32+FOG →48% (capped). Curriculum ~48% on the full fog world
  vs 2% flat = ~24× better; fog barely hurts once warm-started.** 77 tests green (+3 curriculum).
  `runs/curriculum/curriculum_curve.png`.
- [x] **Phase B.1 distance shaping beats the plateau (2026-07-14):** added potential-based
  **distance shaping** (`cfg.shaping_coef`, default 0): reward `= shaping_coef*(dist_before −
  dist_after)` in Manhattan dist to the goal (compass ⇒ available under fog), applied in
  `step_primitive`. Symmetric (+ toward / − away / 0 idle) so oscillation nets zero and it
  telescopes to `coef*dist_start` over a success ⇒ stays ≪ r_goal, never beats reaching the goal.
  Ladder uses `shaping_coef=0.1`. **RESULT vs unshaped:** rung0 93% (was 91), rung1 76% (was 80),
  rung2 24×24 maze **75% MASTERED (was capped 54)**, rung3 32×32 55% (was 47, still capped),
  rung4 32×32+FOG **77% MASTERED (was capped 48)** — 4/5 rungs mastered; full fog world 48%→77%.
  (rung3<rung4 inversion = per-rung eval-set variance; a shared held-out eval set would clean the
  gate — TODO.) 78 tests green (+1 shaping).
- [x] **Phase B.2 PAIRED built (3 units, 2026-07-14) — `genesis/paired.py`:** adversary form =
  **direct learnable distribution** over the 6 `GenParams` knobs (user decision, stability-first):
  Categorical(topo)·Categorical(n_rooms)·Normal(latent z→sigmoid-squash into cfg ranges) ⇒ every
  proposal solvable-by-construction. **Unit 1** `Adversary`/`sample`/`sample_actions`+`log_prob_actions`
  (split for CORRECT REINFORCE — z reparameterized so held fixed via `stop_gradient`, differentiate
  log-prob only). **Unit 2** `regret_eval` = greedy returns of protag & antag on the SAME maps,
  `regret=max(0, R_antag−R_protag)` per map. **Unit 3** `collect_rollout_paired` (resets finished
  envs to the adversary's per-env `GenParams`, not DR), `agent_update` (PPO on adversary maps),
  `adversary_update` (REINFORCE w/ mean-regret baseline), `train_paired` (warm-start protag+antag
  from a curriculum ckpt, adversary warmup, log/eval/ckpt). Locked: 3 players, no two-playerize.
  Smoke-runs end-to-end (3 iters, all three updates, regret computed, ckpt saved). 88 tests green
  (+3 unit1 range/solvable/steer, +2 unit2, +3 unit3 rollout/REINFORCE-direction/smoke... see file).
- [x] **PAIRED ran (2026-07-15), 1500 iters, warm-started from rung4:** protagonist plateaus ~55%
  greedy on the adversary's maps, **mean_regret rose 3→~12** (adversary genuinely hardening maps),
  entropy ~2.9 (not collapsed). Live dashboard = `python -m genesis.watch` (3 replays + primitive
  usage + solved/failed split). **KEY DIAGNOSTIC (256-ep greedy):** clean behavioural split —
  SOLVED eps (avg 39 steps) **90% moving**, mostly Gradient/WallFollow; FAILED eps (avg 131 steps)
  only **18% moving**, **54% A*Expand + 28% Idle, Commit just 3%** ⇒ failure mode = **over-planning /
  plan-forever**: it expands the A* frontier but rarely COMMITS (P3→P11 composition broken), and
  memory (P6/P7/P9) is ~0% throughout (procedural maps never force it).
- [x] **Composition-forcing eval maps built (2026-07-15) — `genesis/eval_maps.py`:** hand-designed,
  solvable-by-construction (explicit agent/goal, R* asserted), parametric in H×W: **u_trap** (wall +
  single offset gap; compass points through the wall), **comb** (bottom spine + vertical dead-end
  teeth luring the agent up), **decoy_pocket** (goal in a pocket whose only opening faces away).
  All three provably **defeat pure gradient** (tested). Trained iter-1500 agent **FAILS all three**
  (u_trap/comb → flip-flops WallFollow↔Gradient, can't sustain a perimeter trace; decoy → 36%
  A*Expand; memory 0%) — honest evidence PAIRED-on-procedural does NOT induce memory composition.
  10 tests (independent-BFS solvability + gradient-defeat + fog). `runs/compmap_*.png` previews.
- [x] **Trained ON comb (2026-07-15) → DEGENERATE COLLAPSE (key result):** warm-started the iter-1500
  agent on pure-comb fog maps, 120 iters. Success fell 52%→5%, **moving fell 31%→2%, A*Expand rose
  to 98%.** The agent hid in A*Expand (a non-moving, never-fails atom) to dodge the pain of failed
  movement = a "plan-forever" local optimum. TWO design flaws exposed: (a) the planning atoms
  (P3/P4/P10) have **no consumption limit** → a free "think" action becomes avoidance; (b)
  goal-distance **shaping fights the task** (comb needs moving AWAY first). ⇒ user reframed the whole
  primitive design.
- **DECISION (user, 2026-07-15): GENESIS v2 = algorithm-PORTFOLIO redesign** (see
  `docs/Portfolio_Redesign_Proposal_2026-07.md`). Sub-algorithmic atoms → **complete, budget-capped
  search algorithms** the controller SELECTS among (A*/Dijkstra/Greedy/RRT — different maps favor
  different ones) + one **Follow** command; scale maps to **128×128** (fewer parallel envs) so the
  budget can't afford full optimal search and the choice matters; thesis → "learn to select/switch
  search algorithms under a joint compute+physical budget, approaching/【beating】 the per-map Virtual
  Best Solver" (achievable only in the fog+budget regime — which we have). Right-angle grids ok,
  complexity can grow. Reuses ~80% infra; rebuilds the primitive layer + map scale + framing. This is
  the Google-Maps analogy arriving as a concrete design.
- [x] **v2 build so far (2026-07-15, CPU-only — see crash note):** (1) `cfg.floodfill_iters` caps the
  solvability flood-fill for big maps (128×128 reset 122ms→14ms, still 0/8 unsolvable; capping only
  shrinks R*, solvability safe). (2) **`genesis/portfolio.py`** — the generic budget-capped best-first
  kernel: one `best_first(passable,start,goal,mode,budget,cfg)` with swappable priority key = A*/
  Dijkstra/Greedy; returns cost + parent + a **forward `route_dir`** (reconstructed) + found +
  n_expanded; `follow_route` walks it. 10 tests green (optimality vs BFS, budget-cap partial, greedy≤
  Dijkstra expansions, vmap). Also comb is now topology family 3 (`_walls_comb`, 82% gradient-defeating).
- [x] **v2 env + training RUNNABLE (2026-07-15, CPU-validated):** `genesis/portfolio_env.py` —
  `PortfolioState` + `reset_v2/obs_v2/step_v2/action_mask_v2`; actions = Idle, Plan-A*, Plan-Dijkstra,
  Plan-Greedy, Follow, Sense (`N_PRIM_V2=6`). **v1-collapse FIX baked in:** a Plan costs energy =
  n_expanded × `PLAN_UNIT` (thinking isn't free; Dijkstra dear, greedy cheap → budget forces Follow).
  Search over fog-known (unknown=passable); Follow executes on the TRUE grid, drops the plan on a
  wall-surprise → re-plan. `genesis/train_v2.py` = full PPO (reuses network/ppo/normalizer/GAE;
  dir-head width 1, unused) + `save/load_v2_checkpoint`. Runs end-to-end on CPU (reward↑, entropy↓,
  ckpt round-trips). 19 v2 tests green (10 kernel + 9 env). **Run:**
  `GENESIS_SIZE=128 GENESIS_ENVS=32 python -m genesis.train_v2` (once hardware stable).
- [x] **v2 GPU-validated + crash-safe + v2 dashboard (2026-07-15):** GPU works (graduated test:
  tiny kernel→env→train_step→full run all survived; crashes are INTERMITTENT power/thermal, not a
  hard fault). train_v2 now **resumes** (net+opt+norm+update+PRNG saved every eval → re-run same
  command to continue) and **logs `metrics.jsonl`** (success, entropy, KL, annealed **lr**). watch.py
  is now **v2-aware** (loads v2 ckpt, renders Plan/Follow episodes + 6-primitive usage panel; shows
  lr/entropy). `python -m genesis.watch runs/v2_128/ckpt --fog`.
- [x] **First 128×128 run (400 iters) — analyzed:** converged ~42% (flat 200–400, entropy 0.83).
  **Plan→Follow composition WORKS** (SOLVED eps = 70% Follow + 30% Plan-Greedy — the v1 collapse is
  fixed). BUT two gaps: (a) **idle paralysis** — 70% Idle overall, FAILED eps = 73% Idle + 25% Sense
  (the "let it learn" bet ran 400 iters and idle did NOT self-correct); (b) **no algorithm selection**
  — only cheap Plan-Greedy ever used (A* 0.2%, Dijkstra 0%).
- [x] **Fixes applied (2026-07-15) — retrain from scratch:** (a) **Idle costs energy** =
  `IDLE_FACTOR(2.0)*b0/max_steps` (pure idling exhausts budget in ~max_steps/2 → can't sit out hard
  maps); (b) **`PLAN_UNIT` 0.4→0.2** so A*/Dijkstra are affordable choices; (c) **training topologies
  = (0,1,2,3)** incl. **comb** (trap family where greedy's heuristic misleads, Dijkstra wins) → a
  REASON to select. 42 v2 tests green + full-command CPU smoke.
- [x] **1000-iter v2 run (128×128 fog, topologies 0-3) — BIG RESULT (2026-07-16):** success **0→66%**
  (still climbing at 1000; 100% random / 72% rooms / 66% comb / 50% maze), entropy 1.70→0.76.
  **(a) IDLE ELIMINATED — 0.0% on EVERY map class** (the idle-energy fix worked; the earlier
  "backfired, 83% idle" reading at update 210 was PREMATURE — it needed the full LR schedule).
  **(b) Plan→Follow composition solid** (Follow 41-69%, Plan-Greedy 18-31%). **(c) ADAPTIVE SENSING
  EMERGED = real context-dependent resource-rational behaviour:** Sense **0.6% on open random** vs
  **38.8% rooms / 25.7% maze** — it learned "don't pay for info on open maps; buy info when fog hides
  structure". Not programmed. This is thesis evidence on the INFORMATION axis.
  **(d) HONEST NEGATIVE — no algorithm selection:** A*/Dijkstra ~0-2.8%, greedy dominates everywhere.
  **DIAGNOSIS (structural, not a training failure):** all cells cost the same to walk and Follow
  re-plans on wall-surprise, so you only need *a* route, not a *good* one ⇒ A*/Dijkstra's extra
  expansions buy optimality the agent has no use for ⇒ cheap greedy is the CORRECT rational choice.
  The portfolio can't differentiate because the maps give it nothing to differentiate on.
- **DECISION (user, 2026-07-16): add WEIGHTED TERRAIN (the banked Option B)** — non-uniform traversal
  costs (cheap "highway" corridors vs expensive terrain) so a sloppy greedy route physically costs
  MORE ENERGY to walk ⇒ A*/Dijkstra's extra compute pays for itself ⇒ real algorithm selection.
  The data identified this as the missing ingredient; it's also the Google-Maps framing.
- [x] **Weighted terrain + REAL selection contrast (2026-07-16):** terrain was added but the run still
  showed "same story" (greedy everywhere) for TWO structural reasons, both fixed: (1) **no decision
  existed** — `terrain_frac` was fixed 0.35 on EVERY map, so one algo was uniformly best; roughness is
  now sampled **per map** from `[terrain_frac_min,max]=[0,0.6]` (clean⇄rough) — that variation IS the
  decision; (2) **A* was unaffordable at scale** — A* expands ~O(area) but saves only ~O(path) walking,
  so per-node pricing punishes it as maps grow (128: ~900-node gap ⇒ break-even needs PLAN_UNIT<~0.07);
  `PLAN_UNIT` 0.2→**0.05**, `terrain_cost` 4→**8**. **Measured contrast (32×32, total = plan+walk):
  CLEAN Greedy 26.0 vs A* 26.8 (greedy wins) | ROUGH Greedy 141.5 vs A* 52.2 (A* wins 2.7×)** ⇒ the
  controller must LOOK at terrain and DECIDE. 125 tests green.
- [x] **AUDIT + MEASUREMENT LAYER (2026-08-18) — the bet was measured and it FAILED.** Full write-up:
  `docs/Audit_and_Tier1_Plan_2026-08.md`. (a) The pre-registered selection test
  `|corr(roughness, Plan-A* share)| > 0.3` came back at **+0.109** on the finished fog-off agent —
  A* 3.1% vs greedy 3.8%, level and marginal. The earlier "A* 4.5% > greedy" reading was at ~220
  updates and did not survive to 1000. (b) **There is nothing to select:** deploying each algorithm
  alone under identical energy accounting, the per-map VBS beats the single best algorithm by only
  **+5.5%** (64², fog on), **Dijkstra wins 0% of maps in ALL 11 swept worlds** (provably dominated:
  admissible Manhattan h + terrain>=1 ⇒ A* never expands more), and the agent already sits ~3 points
  under its own toolkit's ceiling. (c) **Turning fog OFF was the mistake** — it bought +10 points of
  success and destroyed everything interesting: fog-ON has Idle 5.0%, Sense 20.3% and **adaptive**
  (6.5% open vs 27.6% cluttered, corr +0.281), 10.4 re-plans/ep; fog-OFF has **Idle 53.9%**, Sense 0%,
  ~2.4 re-plans/ep.
- [x] **`genesis/experiments/` — the measurement layer** (baselines/SBS/**VBS oracle** through the
  real `step_v2`, unsolved maps charged `b0` per the ASlib/PAR convention; `headroom.py` = the
  **pre-registered gate, don't retrain until VBS−SBS > 20%**; `selection.py` = agent analysis +
  the **depth-≤2 decision-tree control** a reviewer demands first). `train_v2.make_env_config` is now
  the single source of truth so a measurement can't drift from the trained config. 7 new tests.
- [x] **HEADROOM SWEEP (11 worlds, 64²): NO config knob clears the 20% gate.** Best is
  **+11.3% (loose budget b0×2)**, then fog-OFF +9.9%, mild terrain +8.3%; baseline +5.5%. Two
  surprises that contradict the design assumptions in this file: **(i) a LOOSER budget creates MORE
  headroom, not less** (tight budget = +2.6%: when nothing but cheap greedy is affordable there is no
  choice to make — so "the budget must BIND" was tuned the wrong way); **(ii) fog roughly HALVES the
  headroom** (+5.5% vs +9.9%), so the regime with the interesting behaviour is the regime with the
  least selection signal. ⇒ **selection is the wrong axis; config tuning cannot rescue it.**
- **RESUME HERE — do NOT launch another training run.** Next = Phase 1 of the audit doc: five small
  STRUCTURAL edits, each re-measured with `python -m genesis.experiments.headroom` (~1 min/config)
  before the next: fog back ON; **anytime partial plans** (drop the `plan_found` gate on Follow so a
  truncated search is still worth something); **terrain surprise triggers a re-plan**;
  **Weighted-A*(ε) replaces the dominated Dijkstra**; **plan budget becomes an action** (think-cheap
  vs think-hard). Train only when the gate passes.
- **THESIS REFRAME (2026-08-18):** not "algorithm selection" (one-shot, full-information, solved
  since SATzilla 2008 — a depth-2 tree does it), but **embodied metareasoning**: thinking and moving
  debit ONE budget under partial observability, so the right amount of compute *changes mid-episode*
  as sensing reveals structure. No fixed algorithm and no one-shot selector can do that. **Two of the
  three required behaviours already emerged on their own** (adaptive sensing, pervasive re-planning);
  the missing third is choosing *how hard* to think, blocked by exactly the edits above.

- **⚠️ CRASH INSTABILITY (2026-07-15): the laptop REBOOTS under GPU load** — happened repeatedly, even
  on a short 128×128 benchmark. Root cause looks like power/thermal, not code. **Work CPU-only**
  (`JAX_PLATFORMS=cpu` for tests/builds) until the hardware is stable; defer all training. Commit
  often (a hard reboot once zeroed a git object — recovered). When stable, ensure plugged in and
  start light (`GENESIS_ENVS=32`). Git integrity checked clean after each crash so far.
- **GPU: works when it runs** — JAX sees `CudaDevice(id=0)` (RTX 5070 Ti) — but see CRASH note; the
  instability, not visibility, is the current blocker. (Prior WSL NVML outage fix: `wsl --shutdown`.)
- **BANKED IDEA (user, 2026-07-15) — "Google-Maps routing" domain:** RL orchestrating the routing
  toolbox on road-network-style worlds. Decision = **Option A, stay the course**: use the routing
  analogy in the paper's FRAMING ("resource-rational search — compose operations vs run one
  algorithm"), state road networks as future work / follow-up paper. Optional later spice =
  **Option B weighted-terrain topology family** (cheap highway corridors vs costly cells, optional
  time-varying traffic; shortest-path ≠ shortest-distance) — ~days, fits GenParams, consider after
  PAIRED/PLR results land. Do NOT pivot to real road graphs this paper (classical routing (CH) is
  unbeatable static + full-info; our edge is dynamic/partial-info/budgeted — which is what the
  maze lab already tests).

## Stage 1 build order (one unit at a time; math first, then code; confirm each before next)
1. **Scaffold** `~/Genesis`: `pyproject.toml` (py3.12, ruff/pytest), `.gitignore` (.venv, __pycache__,
   wandb/, *.npz), `README.md`, `docs/` (copy the two .md from `/mnt/d/genesis`), `genesis/`, `tests/`.
2. **`config.py`** — `EnvConfig`: H, W, base_cost, B0, max_steps, R_goal, time_penalty, gen-param ranges.
3. **`state.py`** — `SearchState` (chex.dataclass): grid(H,W)int8 {0 empty,1 wall,2 goal}, agent_pos(2),
   goal_pos(2), visit_counts(H,W) (tracked now, COST applied Stage 2), step_count(), done(), key.
4. **`generate.py`** — parameterized grid + BFS flood-fill. Math:
   `R_0={G}; R_{t+1}=R_t ∪ (N(R_t) ∩ Free)`, N=4-neighborhood dilation; converges in ≤ H·W iters
   (`lax.fori_loop`). Sample agent only from reachable mask R*. Start empty-room topology, add walls after.
5. **`env.py`** — `reset(key, params)`, `step(state, action)`, `obs(state)`. step math:
   `p'=clip(p+Δ); p_next = p' if grid[p']!=wall else p; visit_counts[p_next]++; reached=(p_next==goal);
   done=reached|(step+1>=max_steps); reward=R_goal*reached - time_penalty`. Branchless (`jnp.where`),
   jit + vmap clean, no Python loops in hot path. Minimal obs = concat[pos/scale,(goal-pos)/scale,KxK patch].
6. **`tests/test_env.py`** (pytest): agent always in R* over many keys (0 unsolvable, verify w/ independent
   BFS); borders are walls; wall_density=0 ⇒ open interior; wall-step is no-op; goal-step sets done&reached;
   visit_counts increments; vmap independence + seeded determinism.
7. **`bench.py`** — `jit(vmap(reset))`, `jit(vmap(step))`, steps/sec = N·T/wall (warmup excluded) for
   N∈{256,512,1024}. Reference target 50k/sec (proposal claims 444k). Records device + steps/sec.
8. **git** — fresh `git init`, `remote add origin <repo>`, one clean commit (scaffold+docs+Stage 1),
   then **`git push --force origin main`** (overwrites the 2 old commits). **Confirm with user immediately
   before the force-push** — it's irreversible on the remote.

## Deferred until AFTER the watchable slice (do NOT build early — thicken later)
Energy budget/masking, dynamic traversal **cost** application, the full 13 primitives, full
observation (LiDAR/occupancy/memory), PAIRED (Antagonist+Adversary), Transformer controller.
`SearchState` + `apply_action` are shaped so each slots in later.
NOTE: a *minimal* PPO loop is NOT deferred — it is the target of the slice. Start with a tiny action
interface (motor / a few primitives), MLP policy, single-env-config training; expand once it learns.

## How to work here (from the user's protocol)
- **Math first**, then code. When code encodes a formula, comment the formula.
- **Decision protocol:** at any fork, STOP — present ≥2 labeled options with trade-offs + a recommendation;
  wait for a decision. Never decide unilaterally. Present a novel 3rd option if you see one.
- **One focused question** when uncertain — not five. Don't fill gaps with assumptions.
- **One unit at a time** — implement, confirm correct, then continue.
- All JAX-native: jit-compiled, vmappable, no Python loops in the hot path.
- Confirm before destructive/outward-facing actions (rm, force-push).
