"""eval_maps.py — hand-designed COMPOSITION-FORCING evaluation maps.

Procedural maps (random/rooms/maze) rarely *require* more than gradient-descent + wall-following, so
they can't tell us whether the controller CAN compose memory/frontier/subgoal — only that it doesn't
need to. These maps are built so the cheap reactive strategy provably wastes its budget, so success
here is evidence of genuine composition (and the primitive-usage panel shows WHICH primitives wake up).

Every map is solvable-by-construction: we place the agent and goal explicitly, then assert the agent
lies in the goal's flood-fill reachable set R* (same invariant as generate.py, checked eagerly).

Maps (all parametric in cfg.height/width):
  u_trap        a wall with a single offset gap between agent and goal — the compass points straight
                THROUGH the wall, so pure gradient stalls against it; you must detour to the gap.
  comb          a spine corridor with many vertical dead-end teeth; the compass lures you UP each
                tooth (toward the goal's row) into a dead end you must back out of.
  decoy_pocket  the goal sits in a pocket whose only opening faces AWAY from the agent; the compass
                points at the sealed face, so you must first move away from the goal to get around.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from genesis.config import EnvConfig
from genesis.generate import GOAL, WALL, flood_fill_reachable, reveal_disc
from genesis.state import SearchState


def _assemble(cfg: EnvConfig, walls: np.ndarray, agent, goal) -> SearchState:
    """Build a SearchState from an explicit wall bitmap + agent/goal cells (asserts solvability)."""
    H, W = cfg.height, cfg.width
    walls = walls.copy()
    walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True   # solid border always
    walls[goal[0], goal[1]] = walls[agent[0], agent[1]] = False      # endpoints must be free

    free = ~walls
    reachable = np.asarray(flood_fill_reachable(jnp.asarray(free), jnp.array(goal), cfg))
    assert reachable[agent[0], agent[1]], "composition map is unsolvable (agent outside R*)"

    grid = np.where(walls, int(WALL), 0).astype(np.int8)
    grid[goal[0], goal[1]] = int(GOAL)
    agent_pos = jnp.array(agent, jnp.int32)
    goal_pos = jnp.array(goal, jnp.int32)
    known = (reveal_disc(jnp.zeros((H, W), bool), agent_pos, cfg.sensor_radius, cfg)
             if cfg.fog_enabled else jnp.ones((H, W), bool))
    return SearchState(
        grid=jnp.asarray(grid), agent_pos=agent_pos, goal_pos=goal_pos,
        visit_counts=jnp.zeros((H, W), jnp.int32), energy=jnp.float32(cfg.b0),
        memory_buffer=-jnp.ones((cfg.memory_k, 2), jnp.int32),
        mem_head=jnp.int32(0), mem_count=jnp.int32(0), mem_cursor=jnp.int32(0),
        heading=jnp.int32(0), goal_stack=-jnp.ones((cfg.goal_stack_size, 2), jnp.int32),
        goal_depth=jnp.int32(0),
        frontier=jnp.zeros((H, W), bool).at[agent[0], agent[1]].set(True),
        visited=jnp.zeros((H, W), bool),
        g_cost=jnp.full((H, W), jnp.inf, jnp.float32).at[agent[0], agent[1]].set(0.0),
        known=known, scout_reached=jnp.bool_(False), scout_dist=jnp.float32(1.0),
        prim_history=-jnp.ones((cfg.history_len,), jnp.int32),
        step_count=jnp.int32(0), done=jnp.bool_(False), key=jax.random.PRNGKey(0),
    )


def u_trap(cfg: EnvConfig) -> SearchState:
    """Vertical wall with one offset gap. Agent left, goal right; compass points through the wall."""
    H, W = cfg.height, cfg.width
    walls = np.zeros((H, W), bool)
    cw = W // 2
    walls[1:H - 1, cw] = True            # full-height wall...
    gap = H - 3                          # ...with a single gap near the BOTTOM
    walls[gap, cw] = False
    agent = (H // 2, 2)                  # left, mid-height
    goal = (H // 2, W - 3)               # right, mid-height (compass -> straight into the wall)
    return _assemble(cfg, walls, agent, goal)


def comb(cfg: EnvConfig) -> SearchState:
    """Bottom spine + vertical dead-end teeth; the goal tops the far tooth, decoys top the rest."""
    H, W = cfg.height, cfg.width
    walls = np.ones((H, W), bool)
    spine = H - 2
    walls[spine, 1:W - 1] = False                    # open spine along the bottom
    teeth = list(range(2, W - 2, 3))
    real = teeth[-1]                                 # the far tooth is the real one (goal on top)
    for c in teeth:
        walls[2:spine, c] = False                    # carve each tooth up to row 2 (dead end)
    agent = (spine, 1)                               # far end of the spine
    goal = (2, real)                                 # top of the far tooth
    return _assemble(cfg, walls, agent, goal)


def decoy_pocket(cfg: EnvConfig) -> SearchState:
    """Goal sealed in a pocket whose only opening faces away from the agent (compass -> sealed face)."""
    H, W = cfg.height, cfg.width
    walls = np.zeros((H, W), bool)
    gr, gc = H // 2, W - 5
    # box the goal on 3 sides; the ONLY opening is on the right (away from the left-side agent)
    walls[gr - 2:gr + 3, gc - 2] = True              # left face (between agent and goal)
    walls[gr - 2, gc - 2:gc + 3] = True              # top face
    walls[gr + 2, gc - 2:gc + 3] = True              # bottom face
    walls[gr - 2:gr + 3, gc + 2] = True              # right face...
    walls[gr, gc + 2] = False                        # ...with a one-cell opening on the far side
    agent = (H // 2, 2)
    goal = (gr, gc)
    return _assemble(cfg, walls, agent, goal)


COMPOSITION_MAPS = {"u_trap": u_trap, "comb": comb, "decoy_pocket": decoy_pocket}


def build(name: str, cfg: EnvConfig) -> SearchState:
    return COMPOSITION_MAPS[name](cfg)
