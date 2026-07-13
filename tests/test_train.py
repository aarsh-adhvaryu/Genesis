"""RL-stack tests (Phase A.4/A.5): obs normalizer, GAE, and a tiny end-to-end train-step smoke.

The smoke compiles the full pipeline (rollout -> normalizer update -> GAE -> PPO update, all with the
normalizer threaded through) on a 4-env/T4 toy, so signature/shape bugs surface without a real run.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from genesis.config import EnvConfig
from genesis.env import obs_size, reset
from genesis.network import ActorCritic
from genesis.normalizer import RunningNorm, init_norm, normalize, update_norm
from genesis.ppo import PPOConfig, make_optimizer
from genesis.rollout import Transition, compute_gae
from genesis.train import make_train_step


# --------------------------------------------------------------------------- normalizer
def test_update_norm_matches_batch_statistics():
    n = init_norm(3)                                          # tiny prior count -> ~batch stats
    x = jnp.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0], [5.0, 6.0, 7.0]])
    n2 = update_norm(n, x)
    assert np.allclose(np.asarray(n2.mean), np.asarray(x.mean(0)), atol=1e-2)
    assert np.allclose(np.asarray(n2.var), np.asarray(x.var(0)), atol=1e-1)
    assert float(n2.count) > float(n.count)


def test_normalize_standardizes_and_clips():
    n = RunningNorm(jnp.array([1.0, 2.0]), jnp.array([4.0, 9.0]), jnp.float32(10))
    out = np.asarray(normalize(n, jnp.array([3.0, 5.0])))     # (x-mean)/sqrt(var): (2/2, 3/3)
    assert np.allclose(out, [1.0, 1.0], atol=1e-3)
    big = np.asarray(normalize(n, jnp.array([1e6, 1e6])))     # clipped to +10
    assert np.allclose(big, [10.0, 10.0])


# --------------------------------------------------------------------------- GAE
def _blank_transition(value, reward, done):
    """Transition with only the fields compute_gae reads populated (others are placeholders)."""
    z = jnp.zeros_like(value)
    return Transition(obs=z, primitive=z, direction=z, log_prob=z,
                      value=value, reward=reward, done=done, prim_mask=z)


def test_compute_gae_known_values():
    # single env, T=2, gamma=lam=1, no termination, zero values, unit rewards, zero bootstrap.
    value = jnp.zeros((2, 1)); reward = jnp.ones((2, 1)); done = jnp.zeros((2, 1))
    adv, ret = compute_gae(_blank_transition(value, reward, done), jnp.zeros((1,)), 1.0, 1.0)
    assert np.allclose(np.asarray(adv[:, 0]), [2.0, 1.0])     # gae0 = 1 + gae1 = 2 ; gae1 = 1
    assert np.allclose(np.asarray(ret[:, 0]), [2.0, 1.0])     # return = adv + value(0)


# --------------------------------------------------------------------------- train-step smoke
def test_train_step_runs_and_advances_normalizer():
    cfg = EnvConfig(height=7, width=7, max_steps=200)          # reward invariant: 50/(200*.01)=25x ok
    ppo = PPOConfig(n_epochs=1, n_minibatches=2)
    key = jax.random.PRNGKey(0)
    net = ActorCritic(obs_size(cfg), 13, 4, hidden=16, key=key)
    optimizer = make_optimizer(ppo, None)
    opt_state = optimizer.init(eqx.filter(net, eqx.is_array))
    norm = init_norm(obs_size(cfg))
    states = jax.vmap(reset, in_axes=(0, None))(jax.random.split(key, 4), cfg)

    train_step = make_train_step(cfg, ppo, horizon=4, optimizer=optimizer)
    net2, opt_state2, states2, key2, norm2, diag = train_step(
        net, opt_state, states, jax.random.PRNGKey(1), norm)

    assert np.isfinite(float(diag["loss"]))                   # pipeline produced a finite loss
    assert float(norm2.count) > float(norm.count)             # normalizer folded in the rollout obs
