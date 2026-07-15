"""Tests for the composition-forcing evaluation maps.

Two properties matter: (1) every map is SOLVABLE (checked with an independent BFS, not our flood
fill), and (2) every map is GRADIENT-DEFEATING — pure P5 greedy fails within the horizon, so success
requires more than reactive descent. That combination is what makes them a valid composition probe.
"""

from collections import deque

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genesis.config import EnvConfig
from genesis.eval_maps import COMPOSITION_MAPS, build
from genesis.primitives import P5_GRADIENT, step_primitive


def _bfs_reaches(grid, agent, goal):
    """Independent plain-Python BFS (grid: 1==wall)."""
    H, W = grid.shape
    agent, goal = tuple(map(int, agent)), tuple(map(int, goal))
    seen = np.zeros((H, W), bool); seen[agent] = True; q = deque([agent])
    while q:
        r, c = q.popleft()
        if (r, c) == goal:
            return True
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and not seen[nr, nc] and grid[nr, nc] != 1:
                seen[nr, nc] = True; q.append((nr, nc))
    return False


@pytest.mark.parametrize("name", list(COMPOSITION_MAPS))
@pytest.mark.parametrize("size", [24, 32])
def test_map_is_solvable_and_well_formed(name, size):
    cfg = EnvConfig(height=size, width=size)
    s = build(name, cfg)
    grid = np.asarray(s.grid)
    assert (grid == 2).sum() == 1                                    # exactly one goal
    a, g = np.asarray(s.agent_pos), np.asarray(s.goal_pos)
    assert tuple(a) != tuple(g)                                     # non-degenerate
    assert grid[a[0], a[1]] != 1 and grid[g[0], g[1]] != 1          # endpoints free
    assert _bfs_reaches(grid, a, g), f"{name}@{size} not solvable (independent BFS)"


@pytest.mark.parametrize("name", list(COMPOSITION_MAPS))
def test_map_defeats_pure_gradient(name):
    """Pure P5 greedy must FAIL within the horizon — else the map isn't composition-forcing."""
    cfg = EnvConfig(height=24, width=24)
    s = build(name, cfg)
    reached = False
    for _ in range(cfg.max_steps):
        s, r, done = step_primitive(s, jnp.int32(P5_GRADIENT), jnp.int32(0), cfg)
        if bool(done):
            reached = bool(r > 0)
            break
    assert not reached, f"{name} solved by pure gradient — not gradient-defeating"


def test_fog_map_starts_partially_known():
    cfg = EnvConfig(height=32, width=32, fog_enabled=True)
    s = build("comb", cfg)
    assert bool(np.asarray(s.known).sum() < 32 * 32)                # fog active on eval maps too
