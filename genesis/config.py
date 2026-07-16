"""EnvConfig — the immutable bag of constants that defines one GENESIS world type.

Why a frozen dataclass (and not a chex.dataclass):
  - chex.dataclass = a *pytree* of traced JAX arrays (used for SearchState, which flows
    through jit/vmap and changes every step).
  - EnvConfig = *static* configuration. `height`/`width` set array SHAPES, and JAX compiles
    per-shape, so they must be plain Python ints fixed at trace time. `frozen=True` makes the
    whole object hashable, so it can be passed as a `static_argname` to `jax.jit`.

Stage scoping (per CLAUDE.md): Stage 1 uses only the structural + reward + generation fields.
The energy fields (`base_cost`, `b0`) are DECLARED now for a stable struct but are not consumed
until Stage 2 wires in the budget/cost system. Keeping them here avoids reshaping config later.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EnvConfig:
    # --- Structural (STATIC to JAX: these determine array shapes) ---
    height: int = 32          # grid rows (H)
    width: int = 32           # grid cols (W)
    obs_patch: int = 5        # side length K of the KxK local patch in the minimal obs (odd)
    max_steps: int = 256      # episode horizon; ~4x the 32-grid Manhattan diameter (~62) for slack

    # --- Reward (Stage 1 uses r_goal + time_penalty only) ---
    r_goal: float = 50.0          # one-time reward on reaching the goal
    time_penalty: float = 0.01    # small per-step cost; pushes toward shorter routes
    # potential-based distance shaping (dense "getting-warmer" reward): + per step CLOSER to the
    # goal, - per step farther, 0 for staying. shaping = shaping_coef * (dist_before - dist_after)
    # in Manhattan distance to the goal (compass -> available even under fog). 0 = off (default).
    # Symmetric so oscillation nets zero; telescopes to shaping_coef*dist_start over a success, so
    # it stays << r_goal and never beats actually reaching the goal.
    shaping_coef: float = 0.0

    # --- Grid generation: domain-randomization ranges (adversary-driven in Stage 6) ---
    # Stage 1 starts near-empty rooms; BFS flood-fill guarantees solvability regardless of density.
    wall_density_min: float = 0.0
    wall_density_max: float = 0.25

    # --- Topology families (Phase A.1): which families DR samples, and their knob ranges.
    # 0 random / 1 rooms / 2 maze / 3 comb (composition-forcing dead-end teeth). Exp C (zero-shot
    # transfer) trains with a SUBSET here and evaluates on the held-out families. The PAIRED
    # adversary later outputs GenParams directly.
    topologies: tuple = (0, 1, 2)
    n_rooms_min: int = 2          # rooms per side (n×n room grid), rooms family
    n_rooms_max: int = 4          # must stay <= generate._MAX_ROOMS (static unroll bound)
    door_prob_min: float = 0.6    # P(door per room-pair boundary), rooms family
    door_prob_max: float = 1.0
    maze_bias_min: float = 0.25   # P(node carves up) — corridor texture, maze family
    maze_bias_max: float = 0.75
    braid_min: float = 0.0        # P(dead end opened into a loop), all families
    braid_max: float = 0.4
    # solvability flood-fill iteration cap: 0 => exact H*W bound (small maps); for large maps set a
    # generous multiple of the perimeter, e.g. 4*(H+W). Capping only shrinks R* (still solvable).
    floodfill_iters: int = 0

    # --- Weighted terrain (GENESIS v2): non-uniform traversal cost, so ROUTE QUALITY matters.
    # With uniform costs any route is as cheap as any other, so the cheapest planner (greedy) always
    # wins and the portfolio can't differentiate. Rough patches make a sloppy route physically
    # expensive to walk, so A*/Dijkstra's extra compute pays for itself -> real algorithm selection.
    # terrain_frac is sampled PER MAP from [min,max] — this is what creates the DECISION: on a clean
    # map A* saves nothing and greedy wins; on a rough map A*'s detours save far more than they cost.
    # A single fixed fraction would make one algorithm uniformly best => no selection to learn.
    terrain_enabled: bool = False   # opt-in; False => all cells cost 1.0 (v2 pre-terrain behaviour)
    terrain_cost: float = 8.0       # walk-cost multiplier of a ROUGH cell (>=1; 1.0 = no effect)
    terrain_frac_min: float = 0.0   # per-map rough fraction range: 0 = clean map (greedy optimal)...
    terrain_frac_max: float = 0.6   # ...0.6 = very rough (A* optimal). Sampled per episode.
    terrain_block: int = 8          # rough patches are ~block x block (contiguous, so detours matter)

    # --- Fog of war (Phase A.2): partial observability + P8 Sensor Burst ---
    # OFF by default => `known` is all-True, obs is fully observable, and the existing slice/tests
    # are unchanged. Turn ON for the fog experiments. Reveal discs are Chebyshev (square), no
    # line-of-sight (walls don't block sensing within the radius — deferred as future work).
    fog_enabled: bool = False   # opt-in partial observability
    sensor_radius: int = 2      # passive reveal radius each step (short-range sensor); == patch radius
    burst_radius: int = 6       # P8 Sensor Burst active reveal radius (>> sensor_radius)
    occ_crop: int = 9           # side of the egocentric occupancy crop added to obs (odd)

    # --- Energy budget + dynamic traversal cost (Stage 2) ---
    base_cost: float = 1.0       # base traversal cost -> dynamic cost = base_cost * (1 + visit_count)
    b0: float = 100.0            # initial energy budget B0
    lambda_budget: float = 0.0   # weight on the per-step budget-preservation reward lambda*(B_t/B0)

    # --- Working memory (P6/P7/P9): K-slot FIFO ring of bookmarked waypoints ---
    memory_k: int = 16           # number of waypoint slots

    # --- Hierarchical subgoals (P12): stack of intermediate targets ---
    goal_stack_size: int = 4     # max nested subgoals
    subgoal_stride: int = 4      # cells P12 projects a subgoal in the chosen direction

    # --- Multi-step search primitives (P10 Scout / P11 Commit): inner-scan bounds ---
    commit_steps: int = 8        # P11 max steps committed along the discovered path per call
    scout_steps: int = 8         # P10 max virtual greedy steps rolled out (no real movement)

    # --- Controller observation: rolling window of recent primitive calls (13×L one-hot in obs) ---
    history_len: int = 16        # number of most-recent primitive ids surfaced (recent-first)

    def __post_init__(self) -> None:
        # Shapes must be positive.
        assert self.height > 0 and self.width > 0, "grid dims must be positive"
        # The local obs patch is centered on the agent, so its side must be odd.
        assert self.obs_patch % 2 == 1, "obs_patch must be odd (centered on the agent)"
        assert self.max_steps > 0, "max_steps must be positive"
        assert self.shaping_coef >= 0.0, "shaping_coef must be non-negative"
        # Generation ranges must be a valid sub-interval of [0, 1).
        assert 0.0 <= self.wall_density_min <= self.wall_density_max < 1.0, "bad wall-density range"

        # Budget-preservation shaping must not exceed the per-step time penalty, or an agent could
        # FARM positive reward by idling (P0 costs 0 energy -> keeps B high -> +lambda*(B/B0) each
        # step forever). With lambda <= time_penalty the net per-step reward is <= 0 (idling nets 0,
        # wasting energy is penalized), preserving the "must reach the goal" incentive.
        assert 0.0 <= self.lambda_budget <= self.time_penalty, (
            f"lambda_budget ({self.lambda_budget}) must be in [0, time_penalty ({self.time_penalty})]"
        )

        # Topology-family knobs (Phase A.1).
        assert len(self.topologies) > 0 and set(self.topologies) <= {0, 1, 2, 3}, "bad topology set"
        assert 2 <= self.n_rooms_min <= self.n_rooms_max <= 4, "n_rooms must be in [2, 4] (unroll bound)"
        assert 0.0 <= self.door_prob_min <= self.door_prob_max <= 1.0, "bad door-prob range"
        assert 0.0 < self.maze_bias_min <= self.maze_bias_max < 1.0, "bad maze-bias range"
        assert 0.0 <= self.braid_min <= self.braid_max <= 1.0, "bad braid range"

        # Fog knobs (Phase A.2). occ_crop must be odd (centered on the agent); radii non-negative.
        assert self.occ_crop % 2 == 1, "occ_crop must be odd (centered on the agent)"
        assert self.sensor_radius >= 0 and self.burst_radius >= self.sensor_radius, "bad fog radii"

        # Weighted terrain (v2). Cost >= 1 keeps the Manhattan heuristic admissible (it assumes the
        # cheapest possible step), so A* stays optimal — the property that makes it beat greedy.
        assert self.terrain_cost >= 1.0, "terrain_cost must be >= 1 (else Manhattan h is inadmissible)"
        assert 0.0 <= self.terrain_frac_min <= self.terrain_frac_max <= 1.0, "bad terrain_frac range"
        assert self.terrain_block >= 1, "terrain_block must be >= 1"

        # Reward-scaling invariant (roadmap section 6): the goal reward must dwarf the worst
        # possible accumulated cost, or the agent could profit by failing on purpose.
        #   max_episode_cost = max_steps * time_penalty   (Stage 1 has no energy cost yet)
        #   R_goal must be 10-50x that.
        max_episode_cost = self.max_steps * self.time_penalty
        ratio = self.r_goal / max_episode_cost
        assert 10.0 <= ratio <= 50.0, (
            f"R_goal/max_episode_cost = {ratio:.1f}x, must be in [10, 50] "
            f"(R_goal={self.r_goal}, max_episode_cost={max_episode_cost})"
        )
