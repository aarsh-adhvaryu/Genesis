"""The search kernel: optimality checked against an independent BFS, budget limits, batching."""

from collections import deque

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genesis import search as S
from genesis.config import EnvConfig
from genesis.generate import generate

cfg = EnvConfig(height=11, width=11)
H, W = cfg.height, cfg.width


def _open_passable():
    """Open room: interior free, border wall."""
    p = np.zeros((H, W), bool)
    p[1:-1, 1:-1] = True
    return jnp.asarray(p)


def _bfs_dist(passable, start, goal):
    """Independent BFS shortest-path length (or None)."""
    p = np.asarray(passable)
    start, goal = tuple(start), tuple(goal)
    seen = {start}
    q = deque([(start, 0)])
    while q:
        (r, c), d = q.popleft()
        if (r, c) == goal:
            return d
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (r + dr, c + dc)
            if 0 <= n[0] < H and 0 <= n[1] < W and n not in seen and p[n]:
                seen.add(n)
                q.append((n, d + 1))
    return None


@pytest.mark.parametrize("mode", [S.ASTAR, S.DIJKSTRA, S.GREEDY])
def test_finds_and_route_reaches_goal_open(mode):
    p = _open_passable()
    start, goal = jnp.array([1, 1]), jnp.array([9, 9])
    res = S.best_first(p, start, goal, jnp.int32(mode), budget=200, cfg=cfg)
    assert bool(res.found)
    reached, steps = S.follow_route(res.route_dir, start, goal, cfg, max_steps=100)
    assert bool(reached)                                     # the produced route is walkable to goal
    assert int(steps) == 16                                  # and it's a shortest path on an open map


@pytest.mark.parametrize("mode", [S.ASTAR, S.DIJKSTRA])
def test_optimal_cost_matches_bfs_open(mode):
    p = _open_passable()
    start, goal = jnp.array([1, 1]), jnp.array([9, 9])
    res = S.best_first(p, start, goal, jnp.int32(mode), budget=200, cfg=cfg)
    assert float(res.g_cost[9, 9]) == float(_bfs_dist(p, (1, 1), (9, 9)))  # A*/Dijkstra optimal


def test_greedy_expands_no_more_than_dijkstra():
    """On an open map the heuristic is honest, so greedy explores <= uniform-cost Dijkstra."""
    p = _open_passable()
    start, goal = jnp.array([1, 1]), jnp.array([9, 9])
    ng = int(S.best_first(p, start, goal, jnp.int32(S.GREEDY), 200, cfg).n_expanded)
    nd = int(S.best_first(p, start, goal, jnp.int32(S.DIJKSTRA), 200, cfg).n_expanded)
    assert ng <= nd


def test_budget_cap_gives_partial_result():
    p = _open_passable()
    start, goal = jnp.array([1, 1]), jnp.array([9, 9])
    res = S.best_first(p, start, goal, jnp.int32(S.ASTAR), budget=4, cfg=cfg)  # far too few
    assert not bool(res.found)
    assert int(res.n_expanded) <= 4                          # spent at most the budget


def test_unreachable_goal_not_found():
    p = _open_passable()
    p = p.at[1:-1, 5].set(False)                             # seal a full vertical wall (no gap)
    res = S.best_first(p, jnp.array([1, 1]), jnp.array([9, 9]), jnp.int32(S.ASTAR), 200, cfg)
    assert not bool(res.found)


def test_kernel_vmaps_across_a_batch():
    """The kernel must vmap across environments (the JAX-native training requirement)."""
    p = _open_passable()
    starts = jnp.array([[1, 1], [2, 2], [1, 9]])
    goals = jnp.array([[9, 9], [8, 8], [9, 1]])
    fn = jax.vmap(lambda st, go: S.best_first(p, st, go, jnp.int32(S.ASTAR), 200, cfg))
    res = fn(starts, goals)
    assert res.found.shape == (3,) and bool(res.found.all())
    assert res.g_cost.shape == (3, H, W)


def test_astar_optimal_on_generated_maze():
    """On a real maze, A* cost-to-goal equals the independent BFS distance (optimality)."""
    m = jax.jit(generate, static_argnums=1)(jax.random.PRNGKey(3),
                                            EnvConfig(height=11, width=11, topologies=(2,)))
    passable = jnp.asarray(np.asarray(m.grid) != 1)
    start, goal = np.asarray(m.agent_pos), np.asarray(m.goal_pos)
    res = S.best_first(passable, jnp.asarray(start), jnp.asarray(goal), jnp.int32(S.ASTAR),
                        budget=H * W, cfg=cfg)
    assert bool(res.found)
    assert float(res.g_cost[goal[0], goal[1]]) == float(_bfs_dist(passable, tuple(start), tuple(goal)))
    reached, _ = S.follow_route(res.route_dir, jnp.asarray(start), jnp.asarray(goal), cfg, H * W)
    assert bool(reached)
