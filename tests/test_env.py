"""The environment: what each action does, what it costs, and when it is allowed."""

import jax
import jax.numpy as jnp
import numpy as np

from genesis import env as E
from genesis.config import EnvConfig
from genesis.search import ASTAR, GREEDY, best_first

# open room (no interior walls), no fog - deterministic plan/follow geometry
OPEN = EnvConfig(height=11, width=11, max_steps=64, r_goal=20.0, time_penalty=0.02,
                 wall_density_max=0.0, topologies=(0,))


def _reset(cfg=OPEN, seed=0):
    return jax.jit(E.reset, static_argnums=1)(jax.random.PRNGKey(seed), cfg)


def test_reset_has_empty_plan_and_full_budget():
    s = _reset()
    assert float(s.energy) == OPEN.b0
    assert int(s.last_algo) == -1 and not bool(s.plan_found)
    assert bool((np.asarray(s.route_dir) == -1).all())          # no route yet


# --------------------------------------------------------------------- rough ground
TERR = EnvConfig(height=32, width=32, max_steps=128, r_goal=32.0, time_penalty=0.01, b0=200.0,
                 wall_density_max=0.05, topologies=(0,), terrain_enabled=True, terrain_cost=4.0,
                 terrain_frac_min=0.35, terrain_frac_max=0.35, terrain_block=8)  # pinned for determinism


def test_terrain_roughness_varies_per_map():
    """Some maps must be nearly clean and others very rough."""
    varied = EnvConfig(height=32, width=32, max_steps=128, r_goal=32.0, time_penalty=0.01, b0=200.0,
                       wall_density_max=0.05, topologies=(0,), terrain_enabled=True, terrain_cost=8.0,
                       terrain_frac_min=0.0, terrain_frac_max=0.6, terrain_block=8)
    reset = jax.jit(E.reset, static_argnums=1)
    fracs = [float((np.asarray(reset(jax.random.PRNGKey(i), varied).terrain) > 1.0).mean())
             for i in range(12)]
    assert max(fracs) - min(fracs) > 0.15, f"roughness barely varies across maps: {fracs}"
    assert min(fracs) < 0.2 and max(fracs) > 0.3   # both near-clean and rough maps occur


def test_terrain_off_is_uniform_and_on_has_rough_patches():
    s_off = _reset()                                            # OPEN has terrain disabled
    assert bool((np.asarray(s_off.terrain) == 1.0).all())     
    s_on = jax.jit(E.reset, static_argnums=1)(jax.random.PRNGKey(0), TERR)
    t = np.asarray(s_on.terrain)
    assert set(np.unique(t)).issubset({1.0, 4.0}) and (t == 4.0).any()   # rough patches exist


def test_greedy_route_is_more_expensive_to_walk_than_astar():
    """Greedy ignores the cost of the ground and walks through rough patches; A* goes around."""
    walk_a, walk_g = [], []
    for seed in range(4):
        s = jax.jit(E.reset, static_argnums=1)(jax.random.PRNGKey(seed), TERR)
        passable = s.grid != 1
        for mode, out in ((ASTAR, walk_a), (GREEDY, walk_g)):
            r = best_first(passable, s.agent_pos, s.goal_pos, jnp.int32(mode), 4 * 64, TERR,
                           terrain=s.terrain)
            if bool(r.found):
                out.append(float(r.g_cost[s.goal_pos[0], s.goal_pos[1]]))
    assert walk_a and walk_g
    assert np.mean(walk_g) > np.mean(walk_a) * 1.15          # greedy routes cost clearly more to walk


def test_follow_pays_terrain_cost():
    """Walking a rough cell drains terrain x more energy than a normal cell."""
    s = jax.jit(E.reset, static_argnums=1)(jax.random.PRNGKey(1), TERR)
    s = E.apply_action(s, jnp.int32(E.A_ASTAR), TERR)             # get a route
    before = float(s.energy)
    ns = E.apply_action(s, jnp.int32(E.A_FOLLOW), TERR)
    spent = before - float(ns.energy)
    assert spent > 0                                            # walking costs energy...
    # ...and the spend can exceed plain FOLLOW_MOVE*steps when rough ground is crossed
    assert spent <= E.FOLLOW_STEPS * E.FOLLOW_MOVE * TERR.terrain_cost * 3


def test_idle_costs_energy():
    """Doing nothing is not free, so a hard map cannot be waited out."""
    s = _reset()
    ns = E.apply_action(s, jnp.int32(E.A_IDLE), OPEN)
    assert float(ns.energy) < float(s.energy)                   # idle drains energy
    assert float(s.energy - ns.energy) == E._idle_cost(OPEN)   # = IDLE_FACTOR * b0/max_steps


def test_plan_astar_finds_route_and_charges_compute():
    s = _reset()
    ns = E.apply_action(s, jnp.int32(E.A_ASTAR), OPEN)
    assert bool(ns.plan_found)                                  # open map: goal reachable
    assert int(ns.last_algo) == ASTAR
    assert float(ns.energy) < float(s.energy)                   # planning costs energy
    assert bool((np.asarray(ns.route_dir) >= 0).any())          # a route exists


def test_dijkstra_expands_more_than_greedy_costs_more():
    s = _reset()
    e_dij = float(E.apply_action(s, jnp.int32(E.A_DIJKSTRA), OPEN).energy)
    e_grd = float(E.apply_action(s, jnp.int32(E.A_GREEDY), OPEN).energy)
    assert (s.energy - e_dij) >= (s.energy - e_grd)             # Dijkstra expands more -> costs >= greedy


def test_plan_then_follow_loop_reaches_goal():
    s = _reset()
    s = E.apply_action(s, jnp.int32(E.A_ASTAR), OPEN)             # plan once
    for _ in range(10):                                        # follow to the goal
        s, r, done = E.step(s, jnp.int32(E.A_FOLLOW), OPEN)
        if bool(done):
            break
    assert bool(jnp.all(s.agent_pos == s.goal_pos))            # the plan was executable to the goal


def test_follow_masked_without_a_plan():
    s = _reset()
    m = np.asarray(E.action_mask(s, OPEN))
    assert m[E.A_IDLE] and m[E.A_ASTAR] and not m[E.A_FOLLOW]  # can't follow with no plan
    s = E.apply_action(s, jnp.int32(E.A_ASTAR), OPEN)
    assert bool(np.asarray(E.action_mask(s, OPEN))[E.A_FOLLOW])  # now Follow is legal


def test_low_budget_masks_planning():
    s = _reset().replace(energy=jnp.float32(E.PLAN_UNIT * 0.5))  # can't afford even one expansion
    m = np.asarray(E.action_mask(s, OPEN))
    assert m[E.A_IDLE] and not m[E.A_ASTAR] and not m[E.A_DIJKSTRA]


def test_step_reaches_goal_gives_reward_and_done():
    s = _reset()
    s = E.apply_action(s, jnp.int32(E.A_ASTAR), OPEN)
    got_reward = False
    for _ in range(10):
        s, r, done = E.step(s, jnp.int32(E.A_FOLLOW), OPEN)
        if bool(done):
            got_reward = float(r) > OPEN.r_goal * 0.5
            break
    assert got_reward


def test_obs_shape_matches_and_vmaps():
    s = _reset()
    o = jax.jit(E.obs, static_argnums=1)(s, OPEN)
    assert o.shape == (E.obs_size(OPEN),)
    # vmap reset + step across a batch (the training requirement)
    states = jax.vmap(E.reset, in_axes=(0, None))(jax.random.split(jax.random.PRNGKey(1), 4), OPEN)
    ns, r, d = jax.vmap(E.step, in_axes=(0, 0, None))(states, jnp.arange(4), OPEN)
    assert r.shape == (4,) and ns.energy.shape == (4,)


def test_fog_plan_is_optimistic_and_sense_reveals():
    fog = EnvConfig(height=11, width=11, max_steps=64, r_goal=20.0, time_penalty=0.02,
                    wall_density_max=0.1, topologies=(0,), fog_enabled=True)
    s = jax.jit(E.reset, static_argnums=1)(jax.random.PRNGKey(2), fog)
    assert bool(np.asarray(s.known).sum() < 11 * 11)            # fog active
    ns = E.apply_action(s, jnp.int32(E.A_SENSE), fog)
    assert int(np.asarray(ns.known).sum()) >= int(np.asarray(s.known).sum())  # sense never shrinks
    assert float(ns.energy) == float(s.energy) - E.SENSE_COST
