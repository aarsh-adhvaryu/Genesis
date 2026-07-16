"""portfolio_env.py — GENESIS v2 environment: the algorithm-portfolio action space.

Self-contained (reuses generate for walls + portfolio for search), so v1 is untouched. The controller
picks among COMPLETE, budget-capped search algorithms and then walks the route they produce:

  A0 Idle        no-op, but burns life-support energy (idling isn't free — the v2-idle fix)
  A1 Plan-A*     run A* over the fog-known map (unknown=passable) -> store a route
  A2 Plan-Dijk   run Dijkstra (optimal, heuristic-agnostic — wins where A*'s heuristic lies)
  A3 Plan-Greedy run greedy best-first (cheap, rough)
  A4 Follow      walk the stored route over the TRUE grid; stop + drop the plan on a wall-surprise
  A5 Sense       reveal a burst disc (fog)

**The v1-collapse fix:** a Plan costs energy = (nodes expanded) × PLAN_UNIT. "Thinking" is no longer
free, so the agent cannot hide in endless planning — Dijkstra (expands most) is expensive, greedy
(expands least) is cheap, and the budget forces the controller to actually Follow and move. That
compute↔quality tradeoff, priced in energy, is the whole resource-rational game.

Search is over the KNOWN map with unknown=passable (optimistic freespace, like the v1 decision);
Follow executes on the TRUE grid, so a route through an unknown cell that turns out to be a wall
triggers a re-plan — planning under partial information.
"""

from __future__ import annotations

import chex
import jax
import jax.numpy as jnp
from jax import lax

from genesis.config import EnvConfig
from genesis.env import DELTAS
from genesis.generate import WALL, generate, reveal_disc
from genesis.portfolio import ASTAR, DIJKSTRA, GREEDY, best_first, follow_route

# --- v2 action ids ---
A_IDLE, A_ASTAR, A_DIJKSTRA, A_GREEDY, A_FOLLOW, A_SENSE = 0, 1, 2, 3, 4, 5
N_PRIM_V2 = 6
_ALGO_OF = {A_ASTAR: ASTAR, A_DIJKSTRA: DIJKSTRA, A_GREEDY: GREEDY}

# --- energy economy (tunable). Planning is priced per node expanded; the budget must BIND. ---
PLAN_UNIT = 0.05     # energy per node expanded. MUST be low enough that A* is affordable AT SCALE:
                     # A* expands ~O(area) but only saves ~O(path) of walking, so a large map
                     # punishes per-node pricing. At 128 the A*-vs-greedy expansion gap is ~900
                     # nodes; break-even needs PLAN_UNIT ~< 0.07, so 0.05 lets A* win on rough maps
                     # while greedy still wins on clean ones (where A* saves nothing but still costs).
FOLLOW_MOVE = 1.0    # energy per Follow step, scaled by (1+visits) revisit penalty
SENSE_COST = 5.0     # flat, like v1 P8
FOLLOW_STEPS = 8     # cells walked per Follow call
IDLE_FACTOR = 2.0    # Idle energy cost = IDLE_FACTOR * b0/max_steps, so pure idling exhausts the
                     # budget in ~max_steps/IDLE_FACTOR steps — it can't sit out a hard map for free.


def _idle_cost(cfg: EnvConfig) -> float:
    return IDLE_FACTOR * cfg.b0 / cfg.max_steps


def make_terrain(key: jax.Array, cfg: EnvConfig) -> jax.Array:
    """(H,W) f32 per-cell walk-cost multiplier: 1.0 normal ("highway"), `terrain_cost` on rough patches.

    Patches are ~`terrain_block` square (a coarse random field upsampled), NOT per-cell salt-and-pepper,
    so avoiding rough ground requires a real detour — which is what gives A*/Dijkstra something to buy.
    Returns all-ones when terrain is disabled (pre-terrain v2 behaviour).
    """
    H, W = cfg.height, cfg.width
    if not cfg.terrain_enabled:
        return jnp.ones((H, W), jnp.float32)
    k_frac, k_field = jax.random.split(key)
    # roughness is sampled PER MAP: some episodes are clean (greedy optimal), some are rough
    # (A* optimal). That per-map variation IS the decision the controller must learn to make.
    frac = jax.random.uniform(k_frac, (), minval=cfg.terrain_frac_min, maxval=cfg.terrain_frac_max)
    b = cfg.terrain_block
    coarse = jax.random.uniform(k_field, (H // b + 1, W // b + 1))
    upsampled = jnp.repeat(jnp.repeat(coarse, b, axis=0), b, axis=1)[:H, :W]
    return jnp.where(upsampled < frac, jnp.float32(cfg.terrain_cost), jnp.float32(1.0))


def plan_budget(cfg: EnvConfig) -> int:
    """Static per-Plan expansion cap: generous vs the perimeter but << full H*W at large scale, so
    at 128 the budget can't afford a full optimal search on every map."""
    return min(4 * (cfg.height + cfg.width), cfg.height * cfg.width)


@chex.dataclass
class PortfolioState:
    grid: chex.Array         # (H,W) int8  {0 empty,1 wall,2 goal}
    agent_pos: chex.Array    # (2,) int32
    goal_pos: chex.Array     # (2,) int32
    visit_counts: chex.Array  # (H,W) int32
    terrain: chex.Array      # (H,W) f32  per-cell walk-cost multiplier (1.0 = highway, >1 = rough)
    energy: chex.Array       # () f32  remaining budget
    known: chex.Array        # (H,W) bool  fog-sensed cells
    route_dir: chex.Array    # (H,W) int32  forward step along the last plan (-1 = off-route)
    plan_found: chex.Array   # () bool  did the last Plan reach the goal?
    last_algo: chex.Array    # () int32  which algo produced the current plan (-1 = none)
    step_count: chex.Array   # () int32
    done: chex.Array         # () bool
    key: chex.Array          # (2,) uint32


def reset_v2(key: jax.Array, cfg: EnvConfig) -> PortfolioState:
    """Build a v2 state by reusing the v1 generator for walls + solvable placement + fog, then lay a
    weighted-terrain field over it (v1/SearchState is untouched — terrain lives only in v2)."""
    k_map, k_terrain = jax.random.split(key)
    s = generate(k_map, cfg)
    H, W = cfg.height, cfg.width
    return PortfolioState(
        grid=s.grid, agent_pos=s.agent_pos, goal_pos=s.goal_pos, visit_counts=s.visit_counts,
        terrain=make_terrain(k_terrain, cfg),
        energy=jnp.float32(cfg.b0), known=s.known,
        route_dir=-jnp.ones((H, W), jnp.int32), plan_found=jnp.bool_(False), last_algo=jnp.int32(-1),
        step_count=jnp.int32(0), done=jnp.bool_(False), key=s.key,
    )


def _passable_known(state: PortfolioState) -> jax.Array:
    """Search space: NOT (known AND wall). Unknown cells are optimistically passable."""
    return ~(state.known & (state.grid == WALL))


def _known_terrain(state: PortfolioState) -> jax.Array:
    """Terrain the planner can see: true cost where sensed, optimistically CHEAP (1.0) where unknown
    — the same freespace optimism as the walls (discover the real cost on arrival)."""
    return jnp.where(state.known, state.terrain, jnp.float32(1.0))


def _do_plan(state: PortfolioState, algo_mode: int, cfg: EnvConfig) -> PortfolioState:
    """Run one budget-capped search; store the route; charge energy = n_expanded * PLAN_UNIT."""
    res = best_first(_passable_known(state), state.agent_pos, state.goal_pos,
                     jnp.int32(algo_mode), plan_budget(cfg), cfg, terrain=_known_terrain(state))
    cost = res.n_expanded.astype(jnp.float32) * PLAN_UNIT
    return state.replace(route_dir=res.route_dir, plan_found=res.found,
                         last_algo=jnp.int32(algo_mode), energy=state.energy - cost)


def _do_follow(state: PortfolioState, cfg: EnvConfig) -> PortfolioState:
    """Walk the stored route over the TRUE grid for up to FOLLOW_STEPS; a wall-surprise stops it and
    drops the plan (route through an assumed-open cell that is really a wall -> must re-plan)."""
    H, W = cfg.height, cfg.width
    lo = jnp.array([0, 0]); hi = jnp.array([H - 1, W - 1])

    def step(carry, _):
        pos, energy, known, visits, alive, surprised = carry
        d = state.route_dir[pos[0], pos[1]]
        off_route = d < 0
        nxt = jnp.clip(pos + DELTAS[jnp.maximum(d, 0)], lo, hi)
        is_wall = state.grid[nxt[0], nxt[1]] == WALL
        surprise = alive & (~off_route) & is_wall        # route pointed into a real (true-grid) wall
        blocked = off_route | is_wall
        move = alive & (~blocked)
        new_pos = jnp.where(move, nxt, pos)
        v = visits[new_pos[0], new_pos[1]].astype(jnp.float32)
        # walking a ROUGH cell costs terrain× more -> a sloppy greedy route is physically expensive,
        # which is exactly what makes A*/Dijkstra's extra planning compute worth buying.
        terr = state.terrain[new_pos[0], new_pos[1]]
        energy = energy - jnp.where(move, FOLLOW_MOVE * terr * (1.0 + v), 0.0)
        visits = visits.at[new_pos[0], new_pos[1]].add(jnp.where(move, 1, 0))
        known = reveal_disc(known, new_pos, cfg.sensor_radius, cfg) if cfg.fog_enabled else known
        return (new_pos, energy, known, visits, alive & (~blocked), surprised | surprise), None

    init = (state.agent_pos, state.energy, state.known, state.visit_counts,
            jnp.bool_(True), jnp.bool_(False))
    (pos, energy, known, visits, _, surprised), _ = lax.scan(step, init, None, length=FOLLOW_STEPS)
    reached = (pos[0] == state.goal_pos[0]) & (pos[1] == state.goal_pos[1])
    # drop the plan on a wall-surprise (route was stale) so the policy learns to re-plan
    plan_found = state.plan_found & (~surprised) & (~reached)
    return state.replace(agent_pos=pos, energy=energy, known=known, visit_counts=visits,
                         plan_found=plan_found)


def _do_sense(state: PortfolioState, cfg: EnvConfig) -> PortfolioState:
    known = reveal_disc(state.known, state.agent_pos, cfg.burst_radius, cfg) if cfg.fog_enabled \
        else state.known
    return state.replace(known=known, energy=state.energy - SENSE_COST)


def apply_v2(state: PortfolioState, action: jax.Array, cfg: EnvConfig) -> PortfolioState:
    """Dispatch one v2 primitive via lax.switch (only the chosen branch runs — Plans are expensive)."""
    branches = (
        lambda s: s.replace(energy=s.energy - _idle_cost(cfg)),  # A0 Idle burns life-support energy
        lambda s: _do_plan(s, ASTAR, cfg),               # A1 Plan-A*
        lambda s: _do_plan(s, DIJKSTRA, cfg),            # A2 Plan-Dijkstra
        lambda s: _do_plan(s, GREEDY, cfg),              # A3 Plan-Greedy
        lambda s: _do_follow(s, cfg),                    # A4 Follow
        lambda s: _do_sense(s, cfg),                     # A5 Sense
    )
    return lax.switch(jnp.clip(action, 0, N_PRIM_V2 - 1), branches, state)


def action_mask_v2(state: PortfolioState, cfg: EnvConfig) -> jax.Array:
    """(N_PRIM_V2,) legal actions. Idle always legal; Plans need budget for >=1 expansion; Follow
    needs a plan; Sense needs its cost (and only matters under fog)."""
    can_plan = state.energy >= PLAN_UNIT
    mask = jnp.array([True, can_plan, can_plan, can_plan,
                      state.plan_found & (state.energy >= FOLLOW_MOVE),
                      (state.energy >= SENSE_COST) & bool(cfg.fog_enabled)])
    return mask.at[A_IDLE].set(True)


def step_v2(state: PortfolioState, action: jax.Array, cfg: EnvConfig):
    """One v2 environment step. Returns (next_state, reward, done).
    reward = R_goal on arrival − time_penalty + optional distance shaping (compass)."""
    dist_before = jnp.abs(state.agent_pos - state.goal_pos).sum()
    moved = apply_v2(state, action, cfg)
    dist_after = jnp.abs(moved.agent_pos - moved.goal_pos).sum()

    step_count = moved.step_count + 1
    reached = jnp.all(moved.agent_pos == moved.goal_pos)
    timeout = step_count >= cfg.max_steps
    exhausted = moved.energy <= 0.0
    done = reached | timeout | exhausted
    shaping = cfg.shaping_coef * (dist_before - dist_after).astype(jnp.float32)
    reward = cfg.r_goal * reached.astype(jnp.float32) - cfg.time_penalty + shaping
    return moved.replace(step_count=step_count, done=done), reward, done


def obs_size_v2(cfg: EnvConfig) -> int:
    M = cfg.occ_crop
    # pos(2)+rel_goal(2)+budget(1)+frac_known(1)+plan_found(1)+last_algo one-hot(3)
    # +on_route(1)+route_dir one-hot(4)+goal_known(1)+occ crop(M*M)+terrain crop(M*M)
    return 2 + 2 + 1 + 1 + 1 + 3 + 1 + 4 + 1 + 2 * M * M


def obs_v2(state: PortfolioState, cfg: EnvConfig) -> jax.Array:
    """Compact v2 observation: compass to goal, budget, fog occupancy crop, and PLAN state (which
    algorithm produced the current route, whether it reached the goal, and the route's next step)."""
    H, W, M = cfg.height, cfg.width, cfg.occ_crop
    rr = M // 2
    ar, ac = state.agent_pos[0], state.agent_pos[1]
    scale = jnp.array([H, W], jnp.float32)
    pos = state.agent_pos.astype(jnp.float32) / scale
    rel_goal = (state.goal_pos - state.agent_pos).astype(jnp.float32) / scale
    budget = jnp.array([state.energy / cfg.b0], jnp.float32)
    frac_known = jnp.array([state.known.mean()], jnp.float32)
    plan_found = jnp.array([state.plan_found.astype(jnp.float32)])
    algo_oh = jax.nn.one_hot(jnp.clip(state.last_algo, 0, 2), 3) * (state.last_algo >= 0).astype(jnp.float32)
    rd = state.route_dir[ar, ac]
    on_route = jnp.array([(rd >= 0).astype(jnp.float32)])
    rd_oh = jax.nn.one_hot(jnp.maximum(rd, 0), 4) * (rd >= 0).astype(jnp.float32)
    gr, gc = state.goal_pos[0], state.goal_pos[1]
    goal_known = jnp.array([state.known[gr, gc].astype(jnp.float32)])
    occ_full = jnp.where(state.known, (state.grid == WALL).astype(jnp.float32), -1.0)
    occ = lax.dynamic_slice(jnp.pad(occ_full, rr, constant_values=1.0), (ar, ac), (M, M))
    # local TERRAIN cost, normalised to [0,1] (unknown -> -1): the agent must see where the ground is
    # expensive to decide whether a careful (A*) route is worth paying for.
    scale_t = max(float(cfg.terrain_cost), 1.0)
    terr_full = jnp.where(state.known, state.terrain / scale_t, -1.0)
    terr = lax.dynamic_slice(jnp.pad(terr_full, rr, constant_values=1.0), (ar, ac), (M, M))
    return jnp.concatenate([pos, rel_goal, budget, frac_known, plan_found, algo_oh, on_route,
                            rd_oh, goal_known, occ.reshape(-1), terr.reshape(-1)])
