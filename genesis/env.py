"""env.py — the minimal 2D motor: reset / step / obs.

Everything here is branchless (jnp.where, not Python if) so it is clean under jit + vmap with no
Python loops in the hot path. cfg (EnvConfig) is STATIC: pass it as a static arg to jit.

Stage-1 scope: a 4-direction motor + collision + goal/timeout + a minimal observation. The
action->effect step is isolated in `apply_action` so Stage 3 can replace the 4 moves with the 13
primitives WITHOUT changing step()/the training loop. Energy budget, dynamic traversal COST, and
the full observation arrive in later stages.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from genesis.config import EnvConfig
from genesis.generate import WALL, generate, reveal_disc
from genesis.state import SearchState, current_target, selected_waypoint

# Action -> (drow, dcol). 0=up, 1=down, 2=left, 3=right. (row,col) convention.
DELTAS = jnp.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=jnp.int32)
N_ACTIONS = 4
# one-hot depth for the primitive-history obs block; MUST equal primitives.N_PRIMITIVES
# (kept local to avoid an env<-primitives import cycle; the count is fixed at 13 by design).
_N_PRIMITIVES = 13


def _dest_cell(p: jax.Array, action: jax.Array, grid: jax.Array, cfg: EnvConfig) -> jax.Array:
    """Destination of `action` from p with wall collision (wall -> stay put). Returns (2,) int32."""
    H, W = cfg.height, cfg.width
    p_prime = jnp.clip(p + DELTAS[action], jnp.array([0, 0]), jnp.array([H - 1, W - 1]))
    is_wall = grid[p_prime[0], p_prime[1]] == WALL
    return jnp.where(is_wall, p, p_prime)


def action_costs(state: SearchState, cfg: EnvConfig) -> jax.Array:
    """(N_ACTIONS,) energy cost of each action = base_cost * (1 + visit_count[destination]).

    Exposed for the budget-masking that the expensive primitives need (added with the 13-primitive
    action interface). The motor's costs are near-uniform, so masking rarely binds yet.
    """
    p = state.agent_pos
    dests = jax.vmap(lambda a: _dest_cell(p, a, state.grid, cfg))(jnp.arange(N_ACTIONS))  # (A,2)
    vc = state.visit_counts[dests[:, 0], dests[:, 1]].astype(jnp.float32)                 # (A,)
    return cfg.base_cost * (1.0 + vc)


def apply_action(state: SearchState, action: jax.Array, cfg: EnvConfig) -> SearchState:
    """The motor (Stage-1 = 4-dir move). Updates agent_pos (collision), visit_counts, and energy.

    Math (branchless):
        p_next = clip(p+Δ) if not wall else p            # walls block -> no-op
        cost   = base_cost * (1 + visit_count[p_next])   # dynamic traversal cost (BEFORE increment)
        visit_counts[p_next] += 1 ;  energy -= cost
    """
    p = state.agent_pos
    p_next = _dest_cell(p, action, state.grid, cfg)
    # dynamic cost uses the visit count BEFORE this entry: 1st visit -> base, 2nd -> 2*base, ...
    cost = cfg.base_cost * (1.0 + state.visit_counts[p_next[0], p_next[1]].astype(jnp.float32))
    visit_counts = state.visit_counts.at[p_next[0], p_next[1]].add(1)
    # passive sensing: reveal the sensor disc around the new position (no-op cost when fog is off)
    known = reveal_disc(state.known, p_next, cfg.sensor_radius, cfg) if cfg.fog_enabled else state.known
    return state.replace(
        agent_pos=p_next, visit_counts=visit_counts, energy=state.energy - cost, known=known
    )


def step(state: SearchState, action: jax.Array, cfg: EnvConfig):
    """One environment step. Returns (next_state, reward, done).

    Math:
        reached   = (p_next == goal)
        exhausted = (energy <= 0)                          # budget spent -> failure
        done      = reached | (step+1 >= max_steps) | exhausted
        reward    = R_goal*reached - time_penalty + lambda_budget*(max(energy,0)/B0)
    """
    moved = apply_action(state, action, cfg)
    step_count = moved.step_count + jnp.int32(1)
    reached = jnp.all(moved.agent_pos == moved.goal_pos)
    timeout = step_count >= cfg.max_steps
    exhausted = moved.energy <= 0.0
    done = reached | timeout | exhausted
    budget_term = cfg.lambda_budget * (jnp.maximum(moved.energy, 0.0) / cfg.b0)
    reward = cfg.r_goal * reached.astype(jnp.float32) - cfg.time_penalty + budget_term
    next_state = moved.replace(step_count=step_count, done=done)
    return next_state, reward, done


def reset(key: jax.Array, cfg: EnvConfig) -> SearchState:
    """Build a fresh solvable episode. If the (isolated-goal) map placed the agent ON the goal,
    mark it already done so the rollout never sees a degenerate start-on-goal trajectory."""
    state = generate(key, cfg)
    already_solved = jnp.all(state.agent_pos == state.goal_pos)
    return state.replace(done=already_solved)


def obs_size(cfg: EnvConfig) -> int:
    """Obs length: pos(2)+rel_goal(2)+KxK patch+budget(1)+memory(3)+goal_found(1)
    + MxM occupancy crop + (L×13) primitive history + frac_known(1) + goal_known(1)
    + scout_reached(1) + scout_dist(1)."""
    return (4 + cfg.obs_patch * cfg.obs_patch + 1 + 3 + 1 + cfg.occ_crop * cfg.occ_crop
            + cfg.history_len * _N_PRIMITIVES + 2 + 2)


def obs(state: SearchState, cfg: EnvConfig) -> jax.Array:
    """Obs = concat[ pos/scale, rel_goal, KxK patch, energy/B0, mem(3), goal_found,
                     MxM occupancy crop, frac_known, goal_known ].

    Compass framing (fog decision): rel_goal is ALWAYS present — fog hides walls, not the goal
    direction. The KxK patch is centered on the agent (wall-padded); under fog its UNKNOWN cells
    read as the sentinel -1 (with the default sensor_radius == patch radius the patch is always
    fully sensed, so this only bites for configs with a shorter sensor). The MxM egocentric
    occupancy crop is the accumulated map memory: per cell {-1 unknown, 0 free, 1 wall}. When fog
    is off, `known` is all-True so the patch is unchanged and occupancy is just the true local map.
    """
    H, W, K, M = cfg.height, cfg.width, cfg.obs_patch, cfg.occ_crop
    r, rr = K // 2, M // 2
    ar, ac = state.agent_pos[0], state.agent_pos[1]
    scale = jnp.array([H, W], dtype=jnp.float32)
    pos_norm = state.agent_pos.astype(jnp.float32) / scale
    # goal vector points at the CURRENT target (top P12 subgoal if any, else the final goal)
    rel_goal = (current_target(state) - state.agent_pos).astype(jnp.float32) / scale
    # KxK patch: pad grid with WALL and `known` with True (OOB = a known wall). Unknown -> -1.
    # cell (i,j) -> (i+pad, j+pad), so a window centered at (i,j) starts at (i,j) in padded coords.
    gpad = jnp.pad(state.grid, r, constant_values=WALL)
    kpad = jnp.pad(state.known, r, constant_values=True)
    gp = lax.dynamic_slice(gpad, (ar, ac), (K, K)).astype(jnp.float32)
    kp = lax.dynamic_slice(kpad, (ar, ac), (K, K))
    patch = jnp.where(kp, gp, -1.0)
    budget = jnp.array([state.energy / cfg.b0], dtype=jnp.float32)
    # memory: cursor-selected waypoint as a relative vector (zeroed if no memory), + have-memory flag
    sel_pos, has_mem = selected_waypoint(state, cfg.memory_k)
    mem_rel = jnp.where(has_mem, (sel_pos - state.agent_pos).astype(jnp.float32) / scale, 0.0)
    mem_feat = jnp.concatenate([mem_rel, jnp.array([has_mem], dtype=jnp.float32)])
    # search progress: has the P3/P4 frontier discovered the goal yet?
    gr, gc = state.goal_pos[0], state.goal_pos[1]
    goal_found = (state.frontier[gr, gc] | state.visited[gr, gc]).astype(jnp.float32)
    # accumulated egocentric occupancy crop: {-1 unknown, 0 free, 1 wall}; OOB padded as known wall.
    occ_full = jnp.where(state.known, (state.grid == WALL).astype(jnp.float32), -1.0)
    occ_pad = jnp.pad(occ_full, rr, constant_values=1.0)
    occ = lax.dynamic_slice(occ_pad, (ar, ac), (M, M))
    frac_known = jnp.array([state.known.mean()], dtype=jnp.float32)
    goal_known = jnp.array([state.known[gr, gc]], dtype=jnp.float32)
    # primitive history: last L executed primitives as recent-first one-hot; -1 (empty) -> zero row
    hist = jax.nn.one_hot(state.prim_history, _N_PRIMITIVES).reshape(-1)
    # P10 Scout Fork lookahead summary: did a virtual greedy walk reach the goal, and how close.
    scout = jnp.array([state.scout_reached, state.scout_dist], dtype=jnp.float32)
    return jnp.concatenate([pos_norm, rel_goal, patch.reshape(-1), budget, mem_feat,
                            jnp.array([goal_found]), occ.reshape(-1), hist,
                            frac_known, goal_known, scout])
