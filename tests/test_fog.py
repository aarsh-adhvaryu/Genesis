"""Tests for Phase A.2 — fog of war, passive sensing, P8 Sensor Burst, and fog-aware obs.

Fog is opt-in (cfg.fog_enabled). With it OFF, `known` is all-True and everything reduces to the
fully-observable behaviour pinned by test_env/test_primitives. These tests exercise the ON path.
"""

import jax
import jax.numpy as jnp
import numpy as np

from genesis import env as E
from genesis import primitives as P
from genesis.config import EnvConfig
from genesis.generate import generate, reveal_disc

# fog config: small passive sensor (r=1) so P8's larger burst (r=3) is clearly distinguishable
FOG = EnvConfig(height=11, width=11, fog_enabled=True, sensor_radius=1, burst_radius=3)
H, W = FOG.height, FOG.width


# --------------------------------------------------------------------------- reveal_disc math
def test_reveal_disc_is_chebyshev_square():
    """known' = known ∪ {c : max(|Δr|,|Δc|) <= radius} — a filled square, not a diamond/circle."""
    known = jnp.zeros((H, W), bool)
    out = np.asarray(reveal_disc(known, jnp.array([5, 5]), 2, FOG))
    assert out[5, 5] and out[5, 7] and out[3, 3]        # cheb 0, 2, 2 -> revealed
    assert out[7, 7]                                     # corner at cheb 2 (square, not circle)
    assert not out[5, 8] and not out[8, 5]               # cheb 3 -> still hidden
    assert out.sum() == 25                               # a full 5x5 block


def test_reveal_disc_accumulates():
    known = jnp.zeros((H, W), bool).at[1, 1].set(True)
    out = np.asarray(reveal_disc(jnp.asarray(known), jnp.array([5, 5]), 1, FOG))
    assert out[1, 1]                                      # prior knowledge preserved (union)


# --------------------------------------------------------------------------- reset under fog
def test_reset_under_fog_knows_only_sensor_disc():
    s = jax.jit(E.reset, static_argnums=1)(jax.random.PRNGKey(0), FOG)
    known = np.asarray(s.known)
    assert known.sum() < H * W                            # NOT fully observable
    ar, ac = int(s.agent_pos[0]), int(s.agent_pos[1])
    assert known[ar, ac]                                  # agent's own cell is known
    # every known cell lies within the sensor radius of the start
    rows, cols = np.where(known)
    assert np.all(np.maximum(np.abs(rows - ar), np.abs(cols - ac)) <= FOG.sensor_radius)


def test_reset_fog_off_is_fully_observable():
    cfg = EnvConfig(height=11, width=11)                  # fog off (default)
    s = jax.jit(E.reset, static_argnums=1)(jax.random.PRNGKey(0), cfg)
    assert bool(np.asarray(s.known).all())               # known == all True


# --------------------------------------------------------------------------- passive sensing on move
def test_motor_step_reveals_around_new_position():
    s = jax.jit(E.reset, static_argnums=1)(jax.random.PRNGKey(1), FOG)
    before = int(np.asarray(s.known).sum())
    ns = P.apply_primitive(s, jnp.int32(P.P1_MOTOR), jnp.int32(3), FOG)  # step right
    nr, nc = int(ns.agent_pos[0]), int(ns.agent_pos[1])
    assert bool(np.asarray(ns.known)[nr, nc])            # new cell sensed
    assert int(np.asarray(ns.known).sum()) >= before     # knowledge never shrinks


# --------------------------------------------------------------------------- P8 Sensor Burst
def test_p8_is_implemented_in_mask():
    s = jax.jit(E.reset, static_argnums=1)(jax.random.PRNGKey(2), FOG)
    assert bool(np.asarray(P.action_mask(s, FOG))[P.P8_SENSOR])


def test_p8_burst_reveals_more_than_passive_and_costs_5_without_moving():
    s = jax.jit(E.reset, static_argnums=1)(jax.random.PRNGKey(3), FOG)
    passive = P.apply_primitive(s, jnp.int32(P.P0_IDLE), jnp.int32(0), FOG)   # idle: passive only
    burst = P.apply_primitive(s, jnp.int32(P.P8_SENSOR), jnp.int32(0), FOG)   # active burst
    assert int(np.asarray(burst.known).sum()) > int(np.asarray(passive.known).sum())
    assert tuple(np.asarray(burst.agent_pos)) == tuple(np.asarray(s.agent_pos))  # P8 does not move
    assert float(s.energy - burst.energy) == float(P.PRIMITIVE_COST[P.P8_SENSOR])  # flat cost 5


def test_p8_is_noop_on_known_when_fog_off():
    cfg = EnvConfig(height=11, width=11)                  # fog off
    s = jax.jit(E.reset, static_argnums=1)(jax.random.PRNGKey(4), cfg)
    ns = P.apply_primitive(s, jnp.int32(P.P8_SENSOR), jnp.int32(0), cfg)
    assert bool(np.asarray(ns.known).all())              # already all-known -> unchanged


# --------------------------------------------------------------------------- fog-aware obs
def test_obs_occupancy_marks_unknown_and_reports_frac_known():
    s = jax.jit(E.reset, static_argnums=1)(jax.random.PRNGKey(5), FOG)
    o = np.asarray(jax.jit(E.obs, static_argnums=1)(s, FOG))
    frac_known = o[-4]                                     # tail: frac_known, goal_known, scout×2
    assert 0.0 < frac_known < 1.0                         # partial knowledge under fog
    # the occupancy crop block contains at least one unknown (-1) cell near the fogged start
    K2, M2 = FOG.obs_patch**2, FOG.occ_crop**2
    occ = o[4 + K2 + 1 + 3 + 1 : 4 + K2 + 1 + 3 + 1 + M2]
    assert (occ == -1.0).any()                            # unknown sentinel present


def test_obs_compass_present_even_when_goal_unknown():
    """Compass decision: rel_goal is always in obs, even before the goal cell is sensed."""
    s = jax.jit(E.reset, static_argnums=1)(jax.random.PRNGKey(6), FOG)
    o = np.asarray(jax.jit(E.obs, static_argnums=1)(s, FOG))
    scale = np.array([H, W], np.float32)
    expected = (np.asarray(s.goal_pos) - np.asarray(s.agent_pos)) / scale
    assert np.allclose(o[2:4], expected)                  # rel_goal reported regardless of fog
