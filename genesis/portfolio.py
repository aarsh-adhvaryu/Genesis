"""portfolio.py — GENESIS v2: a portfolio of COMPLETE, budget-capped search algorithms.

One generic best-first-search kernel with a SWAPPABLE priority key gives the whole portfolio — the
algorithms differ only in what they prioritise when they pop the frontier:

    A*        f = g + h      (heuristic-guided; fast when h is honest, misled by traps)
    Dijkstra  f = g          (uniform cost; optimal, heuristic-agnostic — wins where h lies)
    Greedy    f = h          (cheapest, roughest; wins under a tight budget on easy maps)

`h` is the Manhattan distance to the goal. Every call runs at most `budget` node expansions over a
`passable` mask (the caller decides: the true grid, or the fog-known map with unknown=passable), so a
Plan is a *resource-bounded* search — under a tight budget it returns a PARTIAL result, which is the
whole point of the resource-rational regime. The kernel is fully JAX-native (fixed-shape scan, no
Python loops in the hot path) so it vmaps across a batch of environments.

Output is a followable route: `came_from` (each cell's step back toward the start) is reconstructed
into `route_dir` (each cell's step FORWARD toward the goal), so a Follow primitive just reads
route_dir[agent] and moves — no separate fragile commit step.

Cell encoding is handled by the caller; here `passable[r,c]` is True where the search may travel.
Directions use env.DELTAS order: 0 up, 1 down, 2 left, 3 right.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from genesis.config import EnvConfig
from genesis.env import DELTAS

# priority modes (the ONLY thing that differs between the portfolio's algorithms)
ASTAR, DIJKSTRA, GREEDY = 0, 1, 2
N_ALGOS = 3

_REVERSE = jnp.array([1, 0, 3, 2], dtype=jnp.int32)   # up<->down, left<->right (DELTAS order)
_INF = jnp.float32(1e9)


class PlanResult(NamedTuple):
    g_cost: jax.Array     # (H,W) f32   cost-from-start (INF where unreached)
    came_from: jax.Array  # (H,W) i32   direction from a cell toward its parent (-1 = none)
    route_dir: jax.Array  # (H,W) i32   direction from a cell FORWARD along the route (-1 = off-route)
    found: jax.Array      # ()    bool  did the search reach (pop) the goal within budget?
    n_expanded: jax.Array  # ()   i32   nodes expanded (the "compute" actually spent)


def _manhattan(goal: jax.Array, cfg: EnvConfig) -> jax.Array:
    rows = jnp.arange(cfg.height)[:, None]
    cols = jnp.arange(cfg.width)[None, :]
    return (jnp.abs(rows - goal[0]) + jnp.abs(cols - goal[1])).astype(jnp.float32)


def _priority(g: jax.Array, h: jax.Array, mode: int) -> jax.Array:
    """f = g + h (A*), g (Dijkstra), or h (Greedy) — selected branchlessly by `mode` (traced)."""
    return jnp.where(mode == DIJKSTRA, g, jnp.where(mode == GREEDY, h, g + h))


def best_first(passable: jax.Array, start: jax.Array, goal: jax.Array, mode, budget: int,
               cfg: EnvConfig, terrain: jax.Array | None = None) -> PlanResult:
    """Run <=`budget` expansions of best-first search from `start` toward `goal` over `passable`.

    `mode` (ASTAR/DIJKSTRA/GREEDY, may be a traced scalar) picks the priority key. Returns a
    PlanResult with the cost field, parent field, a forward route field, and whether the goal was
    reached. `budget` is a static Python int (the scan length).

    `terrain` (H,W, >=1) is the per-cell ENTRY cost; None => uniform 1.0. With weighted terrain the
    algorithms separate: Dijkstra/A* minimise true walk cost (g accumulates terrain) and route AROUND
    rough patches, while Greedy (f=h) ignores g entirely and drives straight through them — a cheap
    plan that is expensive to WALK. Manhattan h stays admissible because terrain >= 1.
    """
    H, W = cfg.height, cfg.width
    h = _manhattan(goal, cfg)
    if terrain is None:
        terrain = jnp.ones((H, W), jnp.float32)
    lo = jnp.array([0, 0]); hi = jnp.array([H - 1, W - 1])

    g0 = jnp.full((H, W), _INF).at[start[0], start[1]].set(0.0)
    open0 = jnp.zeros((H, W), bool).at[start[0], start[1]].set(True)
    closed0 = jnp.zeros((H, W), bool)
    came0 = -jnp.ones((H, W), jnp.int32)
    found0 = jnp.bool_(False)

    def step(carry, _):
        g, opn, closed, came, found = carry
        f = jnp.where(opn, _priority(g, h, mode), _INF)
        idx = jnp.argmin(f.reshape(-1))
        cr, cc = idx // W, idx % W
        do = jnp.isfinite(f.reshape(-1)[idx]) & (~found)      # something to expand & not done
        is_goal = (cr == goal[0]) & (cc == goal[1])

        closed = closed.at[cr, cc].set(jnp.where(do, True, closed[cr, cc]))
        opn = opn.at[cr, cc].set(jnp.where(do, False, opn[cr, cc]))

        nbrs = jnp.clip(jnp.array([cr, cc]) + DELTAS, lo, hi)          # (4,2)
        nr, nc = nbrs[:, 0], nbrs[:, 1]
        relaxable = passable[nr, nc] & (~closed[nr, nc])
        tentative = g[cr, cc] + terrain[nr, nc]          # cost to ENTER the neighbour (terrain-weighted)
        better = relaxable & (tentative < g[nr, nc])
        apply = do & better                                           # (4,)

        g = g.at[nr, nc].min(jnp.where(apply, tentative, _INF))
        came = came.at[nr, nc].set(jnp.where(apply, _REVERSE, came[nr, nc]))  # neighbor -> back to c
        opn = opn.at[nr, nc].set(jnp.where(apply, True, opn[nr, nc]))
        found = found | (do & is_goal)
        return (g, opn, closed, came, found), None

    (g, opn, closed, came, found), _ = lax.scan(
        step, (g0, open0, closed0, came0, found0), None, length=budget)
    route_dir = _reconstruct(came, start, goal, found, cfg, budget)
    return PlanResult(g, came, route_dir, found, closed.sum().astype(jnp.int32))


def _reconstruct(came_from: jax.Array, start: jax.Array, goal: jax.Array, found: jax.Array,
                 cfg: EnvConfig, budget: int) -> jax.Array:
    """Trace goal -> start via `came_from`, writing each cell's FORWARD step toward the goal.

    At cell c the parent is c + DELTAS[came_from[c]]; the parent's forward step is the reverse of that
    (i.e. parent -> c, toward the goal). Bounded by `budget` (a path can't be longer than #expansions).
    """
    H, W = cfg.height, cfg.width
    lo = jnp.array([0, 0]); hi = jnp.array([H - 1, W - 1])
    route0 = -jnp.ones((H, W), jnp.int32)

    def step(carry, _):
        c, route, active = carry
        d_back = came_from[c[0], c[1]]                                # c -> parent (toward start)
        has_parent = active & (d_back >= 0)
        parent = jnp.clip(c + DELTAS[jnp.maximum(d_back, 0)], lo, hi)
        fwd = _REVERSE[jnp.maximum(d_back, 0)]                        # parent -> c (toward goal)
        route = route.at[parent[0], parent[1]].set(
            jnp.where(has_parent, fwd, route[parent[0], parent[1]]))
        reached_start = (parent[0] == start[0]) & (parent[1] == start[1])
        c = jnp.where(has_parent, parent, c)
        return (c, route, has_parent & (~reached_start)), None

    (_, route, _), _ = lax.scan(step, (goal, route0, found), None, length=budget)
    return route


def follow_route(route_dir: jax.Array, start: jax.Array, goal: jax.Array, cfg: EnvConfig,
                 max_steps: int):
    """Walk `route_dir` from `start`; return (reached_goal, n_steps). Used by tests and the Follow
    primitive to check a plan is executable. Stops on arrival or a broken (-1) route cell."""
    H, W = cfg.height, cfg.width
    lo = jnp.array([0, 0]); hi = jnp.array([H - 1, W - 1])

    def step(carry, _):
        pos, steps, done = carry
        d = route_dir[pos[0], pos[1]]
        at_goal = (pos[0] == goal[0]) & (pos[1] == goal[1])
        broken = d < 0
        stop = done | at_goal | broken
        nxt = jnp.clip(pos + DELTAS[jnp.maximum(d, 0)], lo, hi)
        pos = jnp.where(stop, pos, nxt)
        steps = steps + jnp.where(stop, 0, 1)
        return (pos, steps, stop), None

    (pos, steps, _), _ = lax.scan(step, (start, jnp.int32(0), jnp.bool_(False)), None, length=max_steps)
    reached = (pos[0] == goal[0]) & (pos[1] == goal[1])
    return reached, steps
