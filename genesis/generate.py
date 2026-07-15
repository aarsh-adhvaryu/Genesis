"""generate.py — parameterized, SOLVABLE-BY-CONSTRUCTION grid generation (topology families).

The guarantee we need: the agent can always reach the goal. We get it not by checking maps after
the fact, but by *constructing* them so it holds. The key kernel is a BFS flood-fill from the goal
that computes R* = the set of all cells that can reach the goal through open space; we then place
the agent only inside R*. Agent in R*  ==>  a path exists, by definition. This invariant is
independent of HOW the walls were proposed, so every topology family below inherits it for free.

Flood-fill as set-growth (4-connectivity):
    R_0     = {goal}
    R_{t+1} = R_t  ∪  ( N(R_t) ∩ Free )          N = up/down/left/right dilation
Converges to the goal's connected free component in <= H*W iterations (worst case: a snake corridor
through every cell). A fixed H*W-iteration lax.fori_loop is therefore both sufficient and jittable.
This same flood-fill kernel is reused as P3's inner loop (graph node expansion).

Topology families (Phase A.1, publication plan) — selected by GenParams.topology:
  0 RANDOM : each interior cell is wall with prob `wall_density` (the original generator).
  1 ROOMS  : an n×n grid of rooms. Wall lines at rows/cols  L_i = floor(i*(H-1)/n), i=1..n-1;
             each room-pair boundary segment gets a 1-cell door at a uniform offset with prob
             `door_prob` (doors can be withheld — solvability still holds via R* placement).
  2 MAZE   : binary-tree maze (chosen over recursive division: recursion doesn't jit; this is
             one vectorized random bitmap). Passage nodes at odd (r,c); every node carves ONE
             wall — up with prob `maze_bias`, else left (top row must carve left, left column
             must carve up, origin carves nothing). Each node except the origin adds exactly one
             connection  =>  passages form a spanning tree: a PERFECT maze (connected, loop-free).

Braiding (shared post-pass, the plan's dead-end/loop-density knob): a dead end is a free cell with
<=1 free neighbor. With prob `braid_p` it knocks through one eligible adjacent wall — eligible =
wall at 1 step AND free at 2 steps, so the opening always joins two passages (creating a loop) and
can never breach the border (2 steps past a border wall is out of bounds = never free).

GenParams is the future PAIRED adversary's action space: the adversary will OUTPUT these numbers
instead of the domain-randomization sampler drawing them from cfg ranges.

Cell encoding (int8): 0 empty, 1 wall, 2 goal.  Positions are (row, col) int32.
"""

from __future__ import annotations

from functools import partial

import chex
import jax
import jax.numpy as jnp
from jax import lax

from genesis.config import EnvConfig
from genesis.state import SearchState

WALL = jnp.int8(1)
GOAL = jnp.int8(2)

# Topology family ids (GenParams.topology)
TOPO_RANDOM, TOPO_ROOMS, TOPO_MAZE, TOPO_COMB = 0, 1, 2, 3
N_TOPOLOGIES = 4
_MAX_ROOMS = 4  # static unroll bound for the rooms builder (cfg.n_rooms_max must be <= this)

# 4-neighborhood direction set: up, down, left, right (row, col)
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


@chex.dataclass(frozen=True)
class GenParams:
    """One point in map-generation space — the adversary's future action space.

    All fields are traced JAX scalars, so a batch of GenParams vmaps like any pytree.
    topology selects the family; the knobs each family reads are documented per field.
    """

    topology: jax.Array      # int32 in {0 random, 1 rooms, 2 maze}
    wall_density: jax.Array  # f32 [0,1)   RANDOM: P(interior cell is wall)
    n_rooms: jax.Array       # int32 2..4  ROOMS : rooms per side (n×n grid)
    door_prob: jax.Array     # f32 [0,1]   ROOMS : P(door punched per room-pair boundary)
    maze_bias: jax.Array     # f32 (0,1)   MAZE  : P(node carves up) vs left — corridor texture
    braid_p: jax.Array       # f32 [0,1]   ALL   : P(dead end opened into a loop)


def make_gen_params(
    topology: int = TOPO_RANDOM,
    wall_density: float = 0.15,
    n_rooms: int = 3,
    door_prob: float = 1.0,
    maze_bias: float = 0.5,
    braid_p: float = 0.0,
) -> GenParams:
    """Explicit GenParams from Python scalars (tests, eval maps, hand-designed levels)."""
    return GenParams(
        topology=jnp.int32(topology),
        wall_density=jnp.float32(wall_density),
        n_rooms=jnp.int32(n_rooms),
        door_prob=jnp.float32(door_prob),
        maze_bias=jnp.float32(maze_bias),
        braid_p=jnp.float32(braid_p),
    )


def sample_gen_params(key: jax.Array, cfg: EnvConfig) -> GenParams:
    """Domain-randomization sampler: family uniform over cfg.topologies, knobs from cfg ranges.

    cfg.topologies is the train-time family set — Exp C holds classes out by shrinking it.
    In Stage 6 the PAIRED adversary replaces this sampler and emits GenParams directly.
    """
    k_t, k_d, k_n, k_door, k_bias, k_braid = jax.random.split(key, 6)
    choices = jnp.array(cfg.topologies, dtype=jnp.int32)
    return GenParams(
        topology=choices[jax.random.randint(k_t, (), 0, len(cfg.topologies))],
        wall_density=jax.random.uniform(
            k_d, (), minval=cfg.wall_density_min, maxval=cfg.wall_density_max
        ),
        n_rooms=jax.random.randint(k_n, (), cfg.n_rooms_min, cfg.n_rooms_max + 1),
        door_prob=jax.random.uniform(
            k_door, (), minval=cfg.door_prob_min, maxval=cfg.door_prob_max
        ),
        maze_bias=jax.random.uniform(
            k_bias, (), minval=cfg.maze_bias_min, maxval=cfg.maze_bias_max
        ),
        braid_p=jax.random.uniform(k_braid, (), minval=cfg.braid_min, maxval=cfg.braid_max),
    )


# --------------------------------------------------------------------- shift / flood-fill kernels
def _shift(a: jax.Array, dr: int, dc: int) -> jax.Array:
    """Non-wrapping shift: result[r, c] = a[r - dr, c - dc], zero/False-filled at the borders.

    So _shift(mask, dr, dc) PLACES each True of `mask` at (r+dr, c+dc), and
    _shift(field, -dr, -dc)[r, c] READS field[r + dr, c + dc]. Supports |dr|, |dc| <= 2.
    """
    H, W = a.shape
    p = jnp.pad(a, 2)
    return lax.dynamic_slice(p, (2 - dr, 2 - dc), (H, W))


def _neighbors(R: jax.Array) -> jax.Array:
    """N(R): 4-neighborhood dilation via non-wrapping shifts (no jnp.roll — that wraps edges)."""
    return (
        _shift(R, -1, 0) | _shift(R, 1, 0) | _shift(R, 0, -1) | _shift(R, 0, 1)
    )


def reveal_disc(known: jax.Array, center: jax.Array, radius: int, cfg: EnvConfig) -> jax.Array:
    """Fog reveal (Phase A.2): mark every cell within Chebyshev radius of `center` as known.

        known' = known ∪ { c : max(|c_r − center_r|, |c_c − center_c|) ≤ radius }

    Chebyshev (square) disc to match the square obs patch; `radius` is a static Python int (from
    cfg), `center` is traced. No line-of-sight: walls inside the square are revealed too (a cheap,
    vectorized simplification — ray-casting is deferred). Used for both the per-step passive sensor
    and P8's larger active burst.
    """
    rows = jnp.arange(cfg.height)[:, None]
    cols = jnp.arange(cfg.width)[None, :]
    cheb = jnp.maximum(jnp.abs(rows - center[0]), jnp.abs(cols - center[1]))
    return known | (cheb <= radius)


def flood_fill_reachable(free: jax.Array, goal_pos: jax.Array, cfg: EnvConfig) -> jax.Array:
    """R* — boolean (H,W) mask of cells that can reach `goal_pos` through `free` cells.

    Implements R_{t+1} = (R_t ∪ N(R_t)) ∩ Free for `iters` iterations. The exact convergence bound
    is H*W (a snake through every cell), but that is O((H*W)^2) and dominates large-map resets. For
    big maps set `cfg.floodfill_iters` to a generous multiple of the perimeter (e.g. 4*(H+W)):
    capping only SHRINKS the reachable set (a subset of the true R*), so every placed agent is still
    reachable — solvability is preserved, only the maximum agent↔goal path distance is bounded.
    """
    H, W = cfg.height, cfg.width
    iters = H * W if cfg.floodfill_iters <= 0 else min(cfg.floodfill_iters, H * W)
    R0 = jnp.zeros((H, W), dtype=bool).at[goal_pos[0], goal_pos[1]].set(True)

    def body(_, R):
        # grow by one ring, then clip to free space (walls block the flood)
        return (R | _neighbors(R)) & free

    return lax.fori_loop(0, iters, body, R0)


def _sample_true_cell(key: jax.Array, mask: jax.Array, cfg: EnvConfig) -> jax.Array:
    """Uniformly sample one True cell of `mask` as (row, col) — Gumbel-max over a flat masked field.

    argmax(gumbel) over equal logits = a uniform draw; False cells get -inf so they're never picked.
    Fully static-shape (jit/vmap safe): no boolean indexing, no dynamic sizes.
    """
    H, W = cfg.height, cfg.width
    flat = mask.reshape(-1)
    g = jax.random.gumbel(key, (H * W,))
    logits = jnp.where(flat, g, -jnp.inf)
    idx = jnp.argmax(logits)
    return jnp.stack([idx // W, idx % W]).astype(jnp.int32)


# --------------------------------------------------------------------------- topology families
def _walls_random(key: jax.Array, p: GenParams, cfg: EnvConfig) -> jax.Array:
    """RANDOM: iid interior walls — wall[r,c] ~ Bernoulli(wall_density)."""
    return jax.random.uniform(key, (cfg.height, cfg.width)) < p.wall_density


def _walls_rooms(key: jax.Array, p: GenParams, cfg: EnvConfig) -> jax.Array:
    """ROOMS: n×n room grid. Lines at L_i = floor(i*(size-1)/n); one door per boundary segment.

    n = p.n_rooms is TRACED, so we unroll to the static bound _MAX_ROOMS and gate every line/door
    with (i < n) — inactive iterations are branchless no-ops. Door offsets are uniform over the
    segment INTERIOR (L_j+1 .. L_{j+1}-1), which by construction excludes crossing wall lines.
    """
    H, W = cfg.height, cfg.width
    n = p.n_rooms
    walls = jnp.zeros((H, W), dtype=bool)

    # wall line positions (traced): row/col of the i-th line for i = 1..n-1
    def line(i: int, size: int) -> jax.Array:
        return (i * (size - 1)) // n

    for i in range(1, _MAX_ROOMS):
        active = i < n
        r, c = line(i, H), line(i, W)
        walls = walls.at[r, :].set(walls[r, :] | active)  # horizontal line i
        walls = walls.at[:, c].set(walls[:, c] | active)  # vertical line i

    # doors: for line i and boundary segment j, punch one cell with prob door_prob
    for i in range(1, _MAX_ROOMS):
        for j in range(_MAX_ROOMS):
            active = (i < n) & (j < n)
            kh1, kh2, kv1, kv2 = jax.random.split(jax.random.fold_in(key, i * _MAX_ROOMS + j), 4)
            # horizontal line i: segment j spans cols (L_j, L_{j+1}); door in the open interior
            r = line(i, H)
            c0, c1 = line(j, W), line(j + 1, W)
            dc = jnp.clip(c0 + 1 + jax.random.randint(kh1, (), 0, jnp.maximum(c1 - c0 - 1, 1)), 1, W - 2)
            punch = active & (jax.random.uniform(kh2) < p.door_prob)
            walls = walls.at[r, dc].set(walls[r, dc] & ~punch)
            # vertical line i: segment j spans rows (L_j, L_{j+1})
            c = line(i, W)
            r0, r1 = line(j, H), line(j + 1, H)
            dr = jnp.clip(r0 + 1 + jax.random.randint(kv1, (), 0, jnp.maximum(r1 - r0 - 1, 1)), 1, H - 2)
            punch = active & (jax.random.uniform(kv2) < p.door_prob)
            walls = walls.at[dr, c].set(walls[dr, c] & ~punch)
    return walls


def _walls_maze(key: jax.Array, p: GenParams, cfg: EnvConfig) -> jax.Array:
    """MAZE: binary-tree perfect maze, fully vectorized (one random bitmap, no recursion).

    Passage nodes at odd (r,c) with r,c <= size-2. Each node carves ONE opening:
        carve_up   at (r-1, c)  needs a node above  (r >= 3)
        carve_left at (r, c-1)  needs a node left   (c >= 3)
    up is preferred with prob maze_bias; forced when only one direction exists; the origin (1,1)
    carves nothing. #openings = #nodes - 1  =>  passages are a spanning tree (perfect maze).
    """
    H, W = cfg.height, cfg.width
    rows = jnp.arange(H)[:, None]
    cols = jnp.arange(W)[None, :]
    node = (rows % 2 == 1) & (cols % 2 == 1) & (rows < H - 1) & (cols < W - 1)
    prefer_up = jax.random.uniform(key, (H, W)) < p.maze_bias
    can_up = node & (rows >= 3)
    can_left = node & (cols >= 3)
    carve_up = can_up & (prefer_up | ~can_left)
    carve_left = can_left & ~carve_up
    # place the carved opening one cell up / one cell left of its node
    free = node | _shift(carve_up, -1, 0) | _shift(carve_left, 0, -1)
    return ~free


def _walls_comb(key: jax.Array, p: GenParams, cfg: EnvConfig) -> jax.Array:
    """COMB (composition-forcing): a spine corridor with vertical dead-end teeth of random height.

    Everything is wall except: a spine row (near one edge) and, on every other interior column, a
    tooth carved from a random top row down to the spine. Teeth connect ONLY at the spine, so the
    compass lures the agent up a tooth toward the goal's row into a dead end it must back out of —
    gradient descent provably wastes budget whenever agent and goal sit in different teeth (the common
    case under random R* placement). `maze_bias` picks the spine edge (bottom vs top) for variety.

    Fully vectorized (one random per-column top row); no line-of-sight or recursion.
    """
    H, W = cfg.height, cfg.width
    rows = jnp.arange(H)[:, None]
    cols = jnp.arange(W)[None, :]
    k_top = key
    bottom = p.maze_bias >= 0.5                 # reuse a knob: spine at the bottom vs the top
    spine = jnp.where(bottom, H - 2, 1)
    is_tooth = (cols % 2 == 0) & (cols >= 2) & (cols <= W - 3)
    # per-column random tooth top (only meaningful on tooth columns); teeth span [near-spine .. tip]
    tip = jax.random.randint(k_top, (1, W), 2, H - 2)
    lo = jnp.minimum(tip, spine)
    hi = jnp.maximum(tip, spine)
    tooth = is_tooth & (rows >= lo) & (rows <= hi)
    spine_cells = (rows == spine) & (cols >= 1) & (cols <= W - 2)
    return ~(tooth | spine_cells)               # border is OR-ed in by build_from_params


def _braid(key: jax.Array, walls: jax.Array, p: GenParams, cfg: EnvConfig) -> jax.Array:
    """Dead-end removal: dead end (free, <=1 free neighbor) opens one eligible wall w.p. braid_p.

    Eligible direction k: wall at 1 step AND free at 2 steps — the opening joins two passages
    (dead end -> loop). Reading past the border is False, so the border is never breached.
    braid_p is the plan's loop-density knob; (1 - braid_p) preserves dead-end density.
    """
    free = ~walls
    nb_free = [_shift(free, -dr, -dc) for dr, dc in _DIRS]  # [k][r,c] = free[r+dr, c+dc]
    n_free = sum(m.astype(jnp.int32) for m in nb_free)
    dead = free & (n_free <= 1)

    elig = jnp.stack(
        [
            _shift(walls, -dr, -dc) & _shift(free, -2 * dr, -2 * dc)  # wall at 1 step, free at 2
            for dr, dc in _DIRS
        ]
    )  # (4, H, W)
    k_dir, k_do = jax.random.split(key)
    # uniform choice among eligible directions = argmax of Gumbel noise masked to eligible
    g = jax.random.gumbel(k_dir, elig.shape)
    choice = jnp.argmax(jnp.where(elig, g, -jnp.inf), axis=0)
    do = dead & elig.any(axis=0) & (jax.random.uniform(k_do, walls.shape) < p.braid_p)
    for k, (dr, dc) in enumerate(_DIRS):
        opened = do & (choice == k) & elig[k]
        walls = walls & ~_shift(opened, dr, dc)  # clear the wall at (r+dr, c+dc)
    return walls


# --------------------------------------------------------------------------- build pipeline
def build_from_params(key: jax.Array, params: GenParams, cfg: EnvConfig) -> SearchState:
    """Construct one solvable SearchState from an explicit GenParams (the adversary entry point).

    Pipeline: family walls (lax.switch on topology) -> border -> braid -> goal/agent placement.
    Solvability holds for ANY wall proposal because the agent is sampled from R* (flood fill).
    """
    k_fam, k_braid, k_finish = jax.random.split(key, 3)
    H, W = cfg.height, cfg.width

    branches = tuple(partial(f, cfg=cfg)
                     for f in (_walls_random, _walls_rooms, _walls_maze, _walls_comb))
    walls = lax.switch(jnp.clip(params.topology, 0, N_TOPOLOGIES - 1), branches, k_fam, params)

    # always-solid border, applied BEFORE braiding so braid's 2-step rule can never breach it
    rows = jnp.arange(H)[:, None]
    cols = jnp.arange(W)[None, :]
    border = (rows == 0) | (rows == H - 1) | (cols == 0) | (cols == W - 1)
    walls = _braid(k_braid, walls | border, params, cfg)

    return _finish(k_finish, walls, cfg)


def _finish(key: jax.Array, walls: jax.Array, cfg: EnvConfig) -> SearchState:
    """Shared tail: goal on a free cell, R* flood fill, agent inside R*, state assembly."""
    H, W = cfg.height, cfg.width
    k_goal, k_agent = jax.random.split(key, 2)
    free = ~walls

    # --- goal: a uniformly random free cell (free already excludes the border) ---
    goal_pos = _sample_true_cell(k_goal, free, cfg)

    # --- R*: everything that can reach the goal through free space ---
    reachable = flood_fill_reachable(free, goal_pos, cfg)

    # --- agent: uniform over R* \ {goal}; if the goal is isolated, fall back to the goal cell ---
    goal_onehot = jnp.zeros((H, W), dtype=bool).at[goal_pos[0], goal_pos[1]].set(True)
    agent_mask = reachable & (~goal_onehot)
    has_other = agent_mask.any()
    sampled = _sample_true_cell(k_agent, agent_mask, cfg)
    agent_pos = jnp.where(has_other, sampled, goal_pos)   # always inside R*

    # --- encode grid: 0 empty, 1 wall, 2 goal ---
    grid = jnp.where(walls, WALL, jnp.int8(0))
    grid = grid.at[goal_pos[0], goal_pos[1]].set(GOAL)

    # --- fog: start knowing only the sensor disc around the agent; all-True when fog is off ---
    if cfg.fog_enabled:
        known = reveal_disc(jnp.zeros((H, W), dtype=bool), agent_pos, cfg.sensor_radius, cfg)
    else:
        known = jnp.ones((H, W), dtype=bool)

    return SearchState(
        grid=grid,
        agent_pos=agent_pos,
        goal_pos=goal_pos,
        visit_counts=jnp.zeros((H, W), dtype=jnp.int32),
        energy=jnp.float32(cfg.b0),          # start each episode with the full budget B0
        memory_buffer=-jnp.ones((cfg.memory_k, 2), dtype=jnp.int32),  # empty (FIFO ring)
        mem_head=jnp.int32(0),
        mem_count=jnp.int32(0),
        mem_cursor=jnp.int32(0),
        heading=jnp.int32(0),               # face "up" initially (P2 wall-follow updates it)
        goal_stack=-jnp.ones((cfg.goal_stack_size, 2), dtype=jnp.int32),  # no subgoals
        goal_depth=jnp.int32(0),            # 0 = target the final goal
        # seed the abstract search at the agent (P3/P4 grow it; agent itself is unaffected)
        frontier=jnp.zeros((H, W), dtype=bool).at[agent_pos[0], agent_pos[1]].set(True),
        visited=jnp.zeros((H, W), dtype=bool),
        g_cost=jnp.full((H, W), jnp.inf, dtype=jnp.float32).at[agent_pos[0], agent_pos[1]].set(0.0),
        known=known,
        scout_reached=jnp.bool_(False),      # no scout run yet
        scout_dist=jnp.float32(1.0),         # uninformative until P10 is called
        prim_history=-jnp.ones((cfg.history_len,), dtype=jnp.int32),  # empty (recent-first)
        step_count=jnp.int32(0),
        done=jnp.bool_(False),
        key=key,
    )


def generate(key: jax.Array, cfg: EnvConfig) -> SearchState:
    """Production entry point: DR-sample GenParams from cfg ranges, build a solvable map.

    Split discipline: key -> (k_params, k_build), so experiments can re-derive an episode's
    GenParams from its reset key via sample_gen_params(k_params, cfg).
    """
    k_params, k_build = jax.random.split(key, 2)
    return build_from_params(k_build, sample_gen_params(k_params, cfg), cfg)
