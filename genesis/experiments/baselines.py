"""baselines.py — fixed-policy portfolio baselines, the Single Best Solver, and the Virtual Best Solver.

Every claim about the learned controller needs a denominator: what would ONE fixed algorithm have
done on the SAME maps under the SAME energy accounting? This module supplies it.

A "fixed policy" is the simplest honest deployment of a single portfolio algorithm:

    if a usable plan exists       -> Follow it
    elif sensing might unstick it -> Sense      (fog only, every other step, so it alternates)
    else                          -> re-Plan with THIS algorithm

It runs through the real `step_v2`, so fog reveal, terrain-weighted walking, revisit penalties,
budget exhaustion and the action mask are identical to what the agent faces. An illegal intent falls
back to Idle, so a baseline can never cheat by taking an action the agent could not.

COST MODEL (the ASlib/PAR convention). A solved map costs the energy actually spent; an UNSOLVED map
is charged the full budget `b0`. This matters: averaging energy over only the maps a policy solves is
selection-biased -- a policy that solves three easy maps looks "cheapest" while being useless. The
2026-08-18 audit's first pass made exactly that mistake (A* looked cheapest at 181.6 while solving
36% of maps), which is why the penalty is baked in here rather than left to the caller.

    SBS = the single best fixed policy    (lowest MEAN penalized cost over the map set)
    VBS = the per-map oracle              (lowest penalized cost map by map; no fixed policy reaches it)

The VBS-SBS gap is the HEADROOM: the most that perfect per-map algorithm selection could ever win.
When it is small, a flat algorithm-usage profile is the CORRECT policy, not a training failure --
so this number should gate any decision to spend GPU hours on retraining.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from genesis.config import EnvConfig
from genesis.portfolio_env import (A_ASTAR, A_DIJKSTRA, A_FOLLOW, A_GREEDY, A_IDLE, A_SENSE,
                                   action_mask_v2, reset_v2, step_v2)

# name -> the Plan action that policy re-plans with
ALGO_ACTION = {"astar": A_ASTAR, "dijkstra": A_DIJKSTRA, "greedy": A_GREEDY}
DEFAULT_POLICIES = ("astar", "dijkstra", "greedy")


class PolicyResult(NamedTuple):
    solved: jax.Array   # (M,) bool
    energy: jax.Array   # (M,) f32  energy actually spent (b0 - remaining, clipped to [0, b0])
    steps: jax.Array    # (M,) i32  env steps taken before finishing
    cost: jax.Array     # (M,) f32  PENALIZED cost = energy if solved else b0


def _fixed_action(state, cfg: EnvConfig, plan_action: int, sense: bool) -> jax.Array:
    """The fixed-policy rule, evaluated branchlessly so it vmaps/jits with the rest of the env."""
    mask = action_mask_v2(state, cfg)
    # alternate Sense/Plan while stuck: sensing every step would just burn the budget on info
    retry_sense = jnp.bool_(sense) & mask[A_SENSE] & (state.step_count % 2 == 1)
    intent = jnp.where(state.plan_found, jnp.int32(A_FOLLOW),
                       jnp.where(retry_sense, jnp.int32(A_SENSE), jnp.int32(plan_action)))
    return jnp.where(mask[intent], intent, jnp.int32(A_IDLE))   # illegal intent -> the mask's fallback


def _freeze(old, new, done: jax.Array):
    """Hold finished episodes still so they stop spending energy (fixed-shape scan, no early exit)."""
    def pick(o, n):
        d = done.reshape(done.shape + (1,) * (o.ndim - done.ndim))
        return jnp.where(d, o, n)
    return jax.tree_util.tree_map(pick, old, new)


@lru_cache(maxsize=None)
def _runner(cfg: EnvConfig, n_maps: int, sense: bool):
    """One COMPILED rollout per (world, batch size), shared by all three policies.

    Two things make that sharing work, and both matter for sweep cost: `plan_action` is a traced
    argument rather than a closed-over constant, and the jitted function is cached here instead of
    being rebuilt per call (a fresh `def` each call defeats jax's cache -- the plan scan is the
    expensive part of the build, so this is a 3x saving per config).
    EnvConfig is a frozen dataclass, hence hashable, hence usable as a cache key.
    """
    @jax.jit
    def go(key, plan_action):
        st = jax.vmap(reset_v2, in_axes=(0, None))(jax.random.split(key, n_maps), cfg)
        init_solved = jax.vmap(lambda s: jnp.all(s.agent_pos == s.goal_pos))(st)

        def body(carry, _):
            st, done, solved, steps = carry
            act = jax.vmap(_fixed_action, in_axes=(0, None, None, None))(st, cfg, plan_action, sense)
            nxt, rew, d = jax.vmap(step_v2, in_axes=(0, 0, None))(st, act, cfg)
            nxt = _freeze(st, nxt, done)
            newly = d & (~done)
            return (nxt, done | d, solved | (newly & (rew > 0.0)), steps + (~done).astype(jnp.int32)), None

        (fin, _, solved, steps), _ = lax.scan(
            body, (st, init_solved, init_solved, jnp.zeros(n_maps, jnp.int32)),
            None, length=cfg.max_steps)
        spent = jnp.clip(cfg.b0 - fin.energy, 0.0, cfg.b0)
        # PAR-style penalty: an unsolved map is charged the whole budget, not silently dropped.
        cost = jnp.where(solved, spent, jnp.float32(cfg.b0))
        return PolicyResult(solved, spent, steps, cost)

    return go


def run_fixed_policy(cfg: EnvConfig, key: jax.Array, n_maps: int, algo: str,
                     *, sense: bool = True) -> PolicyResult:
    """Roll one fixed policy over `n_maps` maps drawn from `key`. Same key => same maps for every
    policy, which is what makes the per-map VBS comparison legitimate."""
    return _runner(cfg, n_maps, sense)(key, jnp.int32(ALGO_ACTION[algo]))


def portfolio_report(cfg: EnvConfig, *, n_maps: int = 128, seed: int = 0,
                     policies=DEFAULT_POLICIES, sense: bool = True) -> dict:
    """Run every fixed policy on one shared map set; return SBS, VBS and the headroom gap.

    gap = mean(SBS cost) / mean(VBS cost) - 1, i.e. how much a PERFECT per-map selector would save
    over always deploying the single best algorithm.
    """
    key = jax.random.PRNGKey(seed)
    res = {name: run_fixed_policy(cfg, key, n_maps, name, sense=sense) for name in policies}

    cost = np.stack([np.asarray(res[n].cost) for n in policies])        # (P, M)
    solved = np.stack([np.asarray(res[n].solved) for n in policies])
    vbs_cost = cost.min(0)
    vbs_pick = cost.argmin(0)
    means = cost.mean(1)
    sbs_i = int(means.argmin())
    gap = float(means[sbs_i] / vbs_cost.mean() - 1.0)

    return {
        "policies": list(policies), "n_maps": int(n_maps), "seed": int(seed),
        "per_policy": {n: {"solved_frac": float(solved[i].mean()),
                           "mean_cost": float(cost[i].mean()),
                           "mean_energy_solved": float(np.asarray(res[n].energy)[solved[i]].mean())
                           if solved[i].any() else float("nan")}
                       for i, n in enumerate(policies)},
        "sbs": policies[sbs_i], "sbs_cost": float(means[sbs_i]),
        "vbs_cost": float(vbs_cost.mean()),
        "vbs_pick_frac": {n: float((vbs_pick == i).mean()) for i, n in enumerate(policies)},
        "any_solved_frac": float(solved.any(0).mean()),
        "gap": gap,
        "_raw": {"cost": cost, "solved": solved, "vbs_pick": vbs_pick},
    }


def format_report(rep: dict) -> str:
    L = [f"maps={rep['n_maps']} seed={rep['seed']}  "
         f"(a map solved by NO policy: {(1 - rep['any_solved_frac'])*100:.1f}%)", "",
         f"{'policy':<12}{'solves':>9}{'mean cost':>12}{'VBS picks it':>14}"]
    for n in rep["policies"]:
        p = rep["per_policy"][n]
        L.append(f"{n:<12}{p['solved_frac']*100:>8.1f}%{p['mean_cost']:>12.1f}"
                 f"{rep['vbs_pick_frac'][n]*100:>13.1f}%")
    L += ["", f"SBS = {rep['sbs']}   mean cost {rep['sbs_cost']:.1f}",
          f"VBS (per-map oracle) mean cost {rep['vbs_cost']:.1f}",
          "", f">>> HEADROOM (VBS-SBS gap) = {rep['gap']*100:+.1f}%"]
    return "\n".join(L)
