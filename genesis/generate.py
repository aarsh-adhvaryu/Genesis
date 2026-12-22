"""generate.py - random maps that are always solvable.

We do not check maps after building them; we build them so that a route must exist. A flood fill from
the goal finds R*, every cell that can reach the goal through open space, and the robot is placed
inside R*. That holds whatever the walls look like, so every map family below gets it for free.

Flood fill, one ring at a time (4-connected):
    R_0     = {goal}
    R_{t+1} = (R_t + its neighbours) restricted to free cells
It is finished after at most height * width rounds (one long corridor through every cell).

Map families (GenParams.topology):
  0 RANDOM : each interior cell is a wall with probability `wall_density`.
  1 ROOMS  : an n x n grid of rooms. Each shared wall gets a one-cell door with prob. `door_prob`.
  2 MAZE   : a binary-tree maze. Every node at an odd (row, col) opens one wall, up or left, so the
             passages form a tree: everything is connected and there are no loops.
  3 COMB   : a corridor with dead-end teeth. Heading straight for the goal leads into a dead end.

Braiding (all families) opens a dead end into a loop with probability `braid_p`. It only removes a
wall that has free space right behind it, so it can never break the outer border.
"""

from __future__ import annotations

from functools import partial

import chex
import jax
import jax.numpy as jnp
from jax import lax

from genesis.config import EnvConfig
from genesis.grid import GOAL, WALL

# Topology family ids (GenParams.topology)
TOPO_RANDOM, TOPO_ROOMS, TOPO_MAZE, TOPO_COMB = 0, 1, 2, 3
N_TOPOLOGIES = 4
_MAX_ROOMS = 4  # static unroll bound for the rooms builder (cfg.n_rooms_max must be <= this)

# 4-neighborhood direction set: up, down, left, right (row, col)
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


@chex.dataclass
class GridMap:
    """A finished map, before the robot has done anything."""

    grid: jax.Array       # (H, W) int8: 0 empty, 1 wall, 2 goal
    agent_pos: jax.Array  # (2,) int32
    goal_pos: jax.Array   # (2,) int32
    known: jax.Array      # (H, W) bool: cells seen from the start position (all True without fog)


@chex.dataclass(frozen=True)
class GenParams:
    """The settings of one map. All fields are JAX scalars, so a batch of them can be vmapped."""

    topology: jax.Array      # int32: 0 random, 1 rooms, 2 maze, 3 comb
    wall_density: jax.Array  # f32 [0,1)   RANDOM: P(interior cell is wall)
    n_rooms: jax.Array       # int32 2..4  ROOMS : rooms per side (n×n grid)
    door_prob: jax.Array     # f32 [0,1]   ROOMS : P(door punched per room-pair boundary)
    maze_bias: jax.Array     # f32 (0,1)   MAZE  : P(node carves up) vs left - corridor texture
    braid_p: jax.Array       # f32 [0,1]   ALL   : P(dead end opened into a loop)


def make_gen_params(
    topology: int = TOPO_RANDOM,
    wall_density: float = 0.15,
    n_rooms: int = 3,
    door_prob: float = 1.0,
    maze_bias: float = 0.5,
    braid_p: float = 0.0,
) -> GenParams:
    """GenParams from plain Python numbers (for tests and hand-made maps)."""
    return GenParams(
        topology=jnp.int32(topology),
        wall_density=jnp.float32(wall_density),
        n_rooms=jnp.int32(n_rooms),
        door_prob=jnp.float32(door_prob),
        maze_bias=jnp.float32(maze_bias),
        braid_p=jnp.float32(braid_p),
    )


def sample_gen_params(key: jax.Array, cfg: EnvConfig) -> GenParams:
    """Draw a family uniformly from cfg.topologies and its settings from the cfg ranges."""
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
    """N(R): 4-neighborhood dilation via non-wrapping shifts (no jnp.roll - that wraps edges)."""
    return (
        _shift(R, -1, 0) | _shift(R, 1, 0) | _shift(R, 0, -1) | _shift(R, 0, 1)
    )


def reveal_disc(known: jax.Array, center: jax.Array, radius: int, cfg: EnvConfig) -> jax.Array:
    """Mark every cell within `radius` of `center` as known. The area is a square (Chebyshev
    distance), and walls do not block the view."""
    rows = jnp.arange(cfg.height)[:, None]
    cols = jnp.arange(cfg.width)[None, :]
    cheb = jnp.maximum(jnp.abs(rows - center[0]), jnp.abs(cols - center[1]))
    return known | (cheb <= radius)


def flood_fill_reachable(free: jax.Array, goal_pos: jax.Array, cfg: EnvConfig) -> jax.Array:
    """R*: (H, W) mask of the cells that can reach `goal_pos` through `free` cells.

    The exact round count, H * W, is very slow on large maps, so `cfg.floodfill_iters` can cap it. A
    cap only makes R* smaller, so the robot is still always placed somewhere it can reach the goal.
    """
    H, W = cfg.height, cfg.width
    iters = H * W if cfg.floodfill_iters <= 0 else min(cfg.floodfill_iters, H * W)
    R0 = jnp.zeros((H, W), dtype=bool).at[goal_pos[0], goal_pos[1]].set(True)

    def body(_, R):
        # grow by one ring, then clip to free space (walls block the flood)
        return (R | _neighbors(R)) & free

    return lax.fori_loop(0, iters, body, R0)


def _sample_true_cell(key: jax.Array, mask: jax.Array, cfg: EnvConfig) -> jax.Array:
    """Uniformly sample one True cell of `mask` as (row, col) - Gumbel-max over a flat masked field.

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
    """RANDOM: iid interior walls - wall[r,c] ~ Bernoulli(wall_density)."""
    return jax.random.uniform(key, (cfg.height, cfg.width)) < p.wall_density


def _walls_rooms(key: jax.Array, p: GenParams, cfg: EnvConfig) -> jax.Array:
    """ROOMS: n×n room grid. Lines at L_i = floor(i*(size-1)/n); one door per boundary segment.

    n = p.n_rooms is TRACED, so we unroll to the static bound _MAX_ROOMS and gate every line/door
    with (i < n) - inactive iterations are branchless no-ops. Door offsets are uniform over the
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

    Eligible direction k: wall at 1 step AND free at 2 steps - the opening joins two passages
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
def build_from_params(key: jax.Array, params: GenParams, cfg: EnvConfig) -> GridMap:
    """Build one solvable map from explicit settings.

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


def _finish(key: jax.Array, walls: jax.Array, cfg: EnvConfig) -> GridMap:
    """Place the goal on a free cell and the robot inside R*, then work out what it can see."""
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

    return GridMap(grid=grid, agent_pos=agent_pos, goal_pos=goal_pos, known=known)


def generate(key: jax.Array, cfg: EnvConfig) -> GridMap:
    """Draw random settings from the cfg ranges and build a solvable map."""
    k_params, k_build = jax.random.split(key, 2)
    return build_from_params(k_build, sample_gen_params(k_params, cfg), cfg)


def make_terrain(key: jax.Array, cfg: EnvConfig) -> jax.Array:
    """(H, W) walking-cost multiplier: 1.0 on normal ground, `terrain_cost` on rough patches.

    Rough ground comes in patches of about `terrain_block` cells, so avoiding it takes a real detour.
    How much of the map is rough is drawn per map: some maps are clean, some are very rough.
    """
    H, W = cfg.height, cfg.width
    if not cfg.terrain_enabled:
        return jnp.ones((H, W), jnp.float32)
    k_frac, k_field = jax.random.split(key)
    frac = jax.random.uniform(k_frac, (), minval=cfg.terrain_frac_min, maxval=cfg.terrain_frac_max)
    b = cfg.terrain_block
    coarse = jax.random.uniform(k_field, (H // b + 1, W // b + 1))
    upsampled = jnp.repeat(jnp.repeat(coarse, b, axis=0), b, axis=1)[:H, :W]
    return jnp.where(upsampled < frac, jnp.float32(cfg.terrain_cost), jnp.float32(1.0))
