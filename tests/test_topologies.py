"""Phase A.1 topology-generator tests.

The headline invariant — solvable by construction — must hold for EVERY family, and is again
checked with an INDEPENDENT plain-Python BFS so a bug in generate.py cannot mask itself.
Structural tests pin each family's defining property:
  rooms : wall lines exist and carry doors;
  maze  : with braid=0 the free cells form a TREE (edges == vertices - 1, fully connected) —
          the graph-theory definition of a perfect maze;
  braid : converts dead ends into loops (dead ends drop, edges exceed the tree count).
"""

import dataclasses
from collections import deque

import jax
import jax.numpy as jnp
import numpy as np

from genesis.config import EnvConfig
from genesis.generate import (
    TOPO_MAZE,
    TOPO_RANDOM,
    TOPO_ROOMS,
    build_from_params,
    generate,
    make_gen_params,
    sample_gen_params,
)

cfg = EnvConfig()
H, W = cfg.height, cfg.width

_build = jax.jit(build_from_params, static_argnums=2)
_gen_batch = jax.jit(jax.vmap(generate, in_axes=(0, None)), static_argnums=1)


# --------------------------------------------------------------------------- helpers
def independent_bfs_reaches(grid: np.ndarray, agent, goal) -> bool:
    """Plain-Python BFS from agent; True iff it reaches goal. grid: 1 == wall."""
    agent, goal = tuple(int(x) for x in agent), tuple(int(x) for x in goal)
    if agent == goal:
        return True
    seen = np.zeros(grid.shape, bool)
    seen[agent] = True
    q = deque([agent])
    while q:
        r, c = q.popleft()
        if (r, c) == goal:
            return True
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1] and not seen[nr, nc] \
                    and grid[nr, nc] != 1:
                seen[nr, nc] = True
                q.append((nr, nc))
    return False


def free_graph_stats(grid: np.ndarray):
    """(F, E) of the free-cell graph: F free cells (non-wall), E adjacent free pairs."""
    free = grid != 1
    F = int(free.sum())
    E = int((free[:-1, :] & free[1:, :]).sum() + (free[:, :-1] & free[:, 1:]).sum())
    return F, E


def count_dead_ends(grid: np.ndarray) -> int:
    """Free cells with <= 1 free neighbor."""
    free = (grid != 1).astype(int)
    n = np.zeros_like(free)
    n[1:, :] += free[:-1, :]
    n[:-1, :] += free[1:, :]
    n[:, 1:] += free[:, :-1]
    n[:, :-1] += free[:, 1:]
    return int(((free == 1) & (n <= 1)).sum())


def component_size_from(grid: np.ndarray, start) -> int:
    """Size of the free-cell connected component containing `start`."""
    seen = np.zeros(grid.shape, bool)
    seen[tuple(start)] = True
    q = deque([tuple(start)])
    size = 0
    while q:
        r, c = q.popleft()
        size += 1
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1] and not seen[nr, nc] \
                    and grid[nr, nc] != 1:
                seen[nr, nc] = True
                q.append((nr, nc))
    return size


# --------------------------------------------------------------------------- solvability (all families)
def test_solvable_by_construction_every_family():
    """For each family alone, the full production path (generate) yields BFS-solvable maps."""
    from genesis.generate import TOPO_COMB
    for topo in (TOPO_RANDOM, TOPO_ROOMS, TOPO_MAZE, TOPO_COMB):
        cfg_f = dataclasses.replace(cfg, topologies=(topo,))
        n = 150
        states = jax.jit(jax.vmap(generate, in_axes=(0, None)), static_argnums=1)(
            jax.random.split(jax.random.PRNGKey(topo), n), cfg_f
        )
        grids = np.asarray(states.grid)
        agents, goals = np.asarray(states.agent_pos), np.asarray(states.goal_pos)
        bad = [i for i in range(n) if not independent_bfs_reaches(grids[i], agents[i], goals[i])]
        assert bad == [], f"family {topo}: {len(bad)} unsolvable maps, e.g. idx {bad[:5]}"


def test_comb_family_defeats_pure_gradient_mostly():
    """The comb topology exists to force composition: pure greedy should fail on MOST instances."""
    import jax.numpy as jnp
    from genesis.generate import TOPO_COMB, build_from_params, make_gen_params
    from genesis.primitives import P5_GRADIENT, step_primitive
    build = jax.jit(build_from_params, static_argnums=2)
    solved = 0
    for i in range(24):
        s = build(jax.random.PRNGKey(i), make_gen_params(topology=TOPO_COMB, braid_p=0.0), cfg)
        for _ in range(cfg.max_steps):
            s, r, d = step_primitive(s, jnp.int32(P5_GRADIENT), jnp.int32(0), cfg)
            if bool(d):
                solved += bool(r > 0); break
    assert solved <= 24 * 0.4, f"comb too easy for gradient ({solved}/24 solved) — not composition-forcing"


def test_mixed_family_generate_borders_and_goal():
    """DR over all 3 families keeps the base invariants: solid border, exactly one goal."""
    states = _gen_batch(jax.random.split(jax.random.PRNGKey(11), 120), cfg)
    g = np.asarray(states.grid)
    assert (g[:, 0, :] == 1).all() and (g[:, -1, :] == 1).all()
    assert (g[:, :, 0] == 1).all() and (g[:, :, -1] == 1).all()
    assert ((g == 2).sum(axis=(1, 2)) == 1).all()


# --------------------------------------------------------------------------- rooms family
def test_rooms_lines_and_doors():
    """n=4, door_prob=1: every wall line is mostly wall but carries open door cells."""
    p = make_gen_params(topology=TOPO_ROOMS, n_rooms=4, door_prob=1.0, braid_p=0.0)
    g = np.asarray(_build(jax.random.PRNGKey(3), p, cfg).grid)
    n = 4
    for i in range(1, n):
        r = (i * (H - 1)) // n
        row_open = (g[r, 1:-1] != 1).sum()
        assert row_open >= 1, f"horizontal line {i} has no door"
        assert row_open <= n, f"horizontal line {i} has too many openings ({row_open})"
        c = (i * (W - 1)) // n
        col_open = (g[1:-1, c] != 1).sum()
        assert 1 <= col_open <= n, f"vertical line {i} bad door count ({col_open})"


def test_rooms_fully_connected_with_all_doors():
    """door_prob=1 punches every boundary => all free cells form one component."""
    p = make_gen_params(topology=TOPO_ROOMS, n_rooms=3, door_prob=1.0, braid_p=0.0)
    s = _build(jax.random.PRNGKey(5), p, cfg)
    g = np.asarray(s.grid)
    F, _ = free_graph_stats(g)
    assert component_size_from(g, np.asarray(s.goal_pos)) == F


# --------------------------------------------------------------------------- maze family
def test_maze_is_perfect_without_braid():
    """braid=0: free cells form a tree — connected AND edges == vertices - 1 (no loops)."""
    for seed in range(5):
        p = make_gen_params(topology=TOPO_MAZE, maze_bias=0.5, braid_p=0.0)
        s = _build(jax.random.PRNGKey(seed), p, cfg)
        g = np.asarray(s.grid)
        F, E = free_graph_stats(g)
        assert E == F - 1, f"seed {seed}: maze has loops (E={E}, F={F})"
        assert component_size_from(g, np.asarray(s.goal_pos)) == F, f"seed {seed}: disconnected"


def test_braid_turns_dead_ends_into_loops():
    """braid=1 vs braid=0 on the same key: dead ends drop, edge count exceeds the tree bound."""
    key = jax.random.PRNGKey(9)
    g0 = np.asarray(_build(key, make_gen_params(topology=TOPO_MAZE, braid_p=0.0), cfg).grid)
    g1 = np.asarray(_build(key, make_gen_params(topology=TOPO_MAZE, braid_p=1.0), cfg).grid)
    assert count_dead_ends(g1) < count_dead_ends(g0)
    F1, E1 = free_graph_stats(g1)
    assert E1 > F1 - 1, "braid=1 should create loops (edges beyond the tree count)"


# --------------------------------------------------------------------------- sampling / determinism
def test_topology_restriction_respected():
    """cfg.topologies=(maze,) => every DR sample is the maze family (Exp C's holdout mechanism)."""
    cfg_m = dataclasses.replace(cfg, topologies=(TOPO_MAZE,))
    keys = jax.random.split(jax.random.PRNGKey(21), 64)
    ps = jax.jit(jax.vmap(sample_gen_params, in_axes=(0, None)), static_argnums=1)(keys, cfg_m)
    assert (np.asarray(ps.topology) == TOPO_MAZE).all()


def test_topology_sampling_covers_all_families():
    """With all families active, DR sampling actually produces each of them."""
    keys = jax.random.split(jax.random.PRNGKey(22), 256)
    ps = jax.jit(jax.vmap(sample_gen_params, in_axes=(0, None)), static_argnums=1)(keys, cfg)
    assert set(np.unique(np.asarray(ps.topology))) == {0, 1, 2}


def test_build_from_params_deterministic():
    p = make_gen_params(topology=TOPO_ROOMS, n_rooms=3, door_prob=0.8, braid_p=0.2)
    a = _build(jax.random.PRNGKey(42), p, cfg)
    b = _build(jax.random.PRNGKey(42), p, cfg)
    assert (a.grid == b.grid).all()
    assert (a.agent_pos == b.agent_pos).all() and (a.goal_pos == b.goal_pos).all()
