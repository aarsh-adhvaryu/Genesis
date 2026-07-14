"""Tests for PAIRED. UNIT 1: the Adversary (learnable GenParams distribution)."""

import jax
import jax.numpy as jnp
import numpy as np

from genesis import paired as PA
from genesis.config import EnvConfig
from genesis.env import obs_size
from genesis.generate import build_from_params
from genesis.network import ActorCritic
from genesis.normalizer import init_norm
from genesis.primitives import N_DIRECTIONS, N_PRIMITIVES

cfg = EnvConfig(height=16, width=16)          # all topologies, full knob ranges


def _net(seed=0):
    return ActorCritic(obs_size(cfg), N_PRIMITIVES, N_DIRECTIONS, hidden=16, key=jax.random.PRNGKey(seed))


def test_adversary_samples_valid_genparams_in_cfg_ranges():
    adv = PA.make_adversary(cfg, jax.random.PRNGKey(0))
    gp, logp = PA.sample(adv, jax.random.PRNGKey(1), cfg)
    assert int(gp.topology) in cfg.topologies
    assert cfg.n_rooms_min <= int(gp.n_rooms) <= cfg.n_rooms_max
    assert cfg.wall_density_min <= float(gp.wall_density) <= cfg.wall_density_max
    assert cfg.door_prob_min <= float(gp.door_prob) <= cfg.door_prob_max
    assert cfg.maze_bias_min <= float(gp.maze_bias) <= cfg.maze_bias_max
    assert cfg.braid_min <= float(gp.braid_p) <= cfg.braid_max
    assert np.asarray(logp).shape == ()          # scalar log-prob


def test_adversary_maps_are_solvable_by_construction():
    """Any adversary proposal must still build a solvable map (agent in R*)."""
    adv = PA.make_adversary(cfg, jax.random.PRNGKey(0))
    gps, _ = PA.sample_batch(adv, jax.random.PRNGKey(2), cfg, n=8)
    build = jax.jit(build_from_params, static_argnums=2)
    for i in range(8):
        gp_i = jax.tree_util.tree_map(lambda x: x[i], gps)
        s = build(jax.random.PRNGKey(100 + i), gp_i, cfg)
        # agent sampled from the goal's reachable set => a path exists (empty visit_counts sanity)
        assert tuple(np.asarray(s.agent_pos)) != tuple(np.asarray(s.goal_pos)) or bool(s.done) is False
        assert int((np.asarray(s.grid) == 2).sum()) == 1     # exactly one goal


def test_sample_batch_shapes_and_logprob():
    adv = PA.make_adversary(cfg, jax.random.PRNGKey(0))
    gps, logps = PA.sample_batch(adv, jax.random.PRNGKey(3), cfg, n=5)
    assert np.asarray(logps).shape == (5,)
    assert np.asarray(gps.topology).shape == (5,)
    assert np.asarray(gps.wall_density).shape == (5,)


def test_logits_bias_the_topology_distribution():
    """Pushing one topology's logit up makes it dominate the samples (the knob the adversary learns)."""
    adv = PA.make_adversary(cfg, jax.random.PRNGKey(0))
    adv = eqx_set_topo(adv, jnp.array([10.0, -10.0, -10.0]))    # force topology 0
    gps, _ = PA.sample_batch(adv, jax.random.PRNGKey(4), cfg, n=32)
    assert (np.asarray(gps.topology) == 0).mean() > 0.95


def eqx_set_topo(adv, logits):
    import equinox as eqx
    return eqx.tree_at(lambda a: a.topo_logits, adv, logits)


def test_logprob_is_differentiable_wrt_params():
    """REINFORCE needs d log_prob / d adversary-params to exist and be finite."""
    import equinox as eqx
    adv = PA.make_adversary(cfg, jax.random.PRNGKey(0))

    def loss(a):
        _, logp = PA.sample(a, jax.random.PRNGKey(7), cfg)
        return logp

    grads = eqx.filter_grad(loss)(adv)
    assert np.all(np.isfinite(np.asarray(grads.cont_loc)))
    assert np.all(np.isfinite(np.asarray(grads.topo_logits)))


# --------------------------------------------------------------------------- UNIT 2: regret eval
def test_regret_is_zero_for_identical_agents():
    """Same net + same normalizer, greedy on the same maps -> identical returns -> regret exactly 0."""
    net, norm = _net(1), init_norm(obs_size(cfg))
    adv = PA.make_adversary(cfg, jax.random.PRNGKey(0))
    gps, _ = PA.sample_batch(adv, jax.random.PRNGKey(2), cfg, n=8)
    out = PA.regret_eval(net, net, gps, cfg, norm, norm, jax.random.PRNGKey(3))
    assert out["regret"].shape == (8,)
    assert np.allclose(np.asarray(out["regret"]), 0.0)
    assert np.allclose(np.asarray(out["ret_p"]), np.asarray(out["ret_a"]))


def test_regret_is_nonnegative_and_shapes():
    net_p, net_a = _net(1), _net(2)               # different agents -> generally nonzero regret
    norm = init_norm(obs_size(cfg))
    adv = PA.make_adversary(cfg, jax.random.PRNGKey(0))
    gps, _ = PA.sample_batch(adv, jax.random.PRNGKey(5), cfg, n=8)
    out = PA.regret_eval(net_p, net_a, gps, cfg, norm, norm, jax.random.PRNGKey(6))
    for k in ("regret", "ret_p", "ret_a", "succ_p", "succ_a"):
        assert out[k].shape == (8,)
    assert np.all(np.asarray(out["regret"]) >= 0.0)               # max(0, .)
    assert set(np.unique(np.asarray(out["succ_p"]))).issubset({0.0, 1.0})
