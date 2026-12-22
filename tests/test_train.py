"""Training: the pieces of PPO on numbers worked out by hand, then a tiny real run that is saved,
interrupted, continued and reloaded."""

import dataclasses
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genesis.config import make_env_config
from genesis.env import N_ACTIONS, obs_size
from genesis.network import ActorCritic
from genesis.normalizer import RunningNorm, init_norm, normalize, update_norm
from genesis.ppo import PPOConfig, Transition, compute_gae
from genesis.runs import can_resume, load_checkpoint, save_checkpoint
from genesis.train import train

CFG = make_env_config(12)


def test_update_norm_matches_batch_statistics():
    x = jnp.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0], [5.0, 6.0, 7.0]])
    n = update_norm(init_norm(3), x)
    assert np.allclose(n.mean, x.mean(0), atol=1e-2) and np.allclose(n.var, x.var(0), atol=1e-1)


def test_normalize_standardizes_and_clips():
    n = RunningNorm(jnp.array([1.0, 2.0]), jnp.array([4.0, 9.0]), jnp.float32(10))
    assert np.allclose(normalize(n, jnp.array([3.0, 5.0])), [1.0, 1.0], atol=1e-3)
    assert np.allclose(normalize(n, jnp.array([1e6, 1e6])), [10.0, 10.0])


def test_compute_gae_known_values():
    """Two steps, reward 1 each, no discounting, critic always 0: advantages are 2 then 1."""
    zero, one = jnp.zeros((2, 1)), jnp.ones((2, 1))
    tr = Transition(obs=zero, action=zero, log_prob=zero, value=zero, reward=one, done=zero, mask=zero)
    adv, ret = compute_gae(tr, jnp.zeros((1,)), 1.0, 1.0)
    assert np.allclose(adv[:, 0], [2.0, 1.0]) and np.allclose(ret[:, 0], [2.0, 1.0])


def test_checkpoint_roundtrip(tmp_path):
    d = obs_size(CFG)
    net = ActorCritic(d, N_ACTIONS, hidden=16, key=jax.random.PRNGKey(1))
    norm = RunningNorm(jnp.arange(d, dtype=jnp.float32), jnp.ones(d) * 2, jnp.float32(123.0))
    path = save_checkpoint(str(tmp_path / "ck"), net, norm, CFG, hidden=16, seed=7, update=42)
    net2, norm2, meta, cfg2 = load_checkpoint(path)
    o = jax.random.normal(jax.random.PRNGKey(9), (d,))
    for a, b in zip(net(o), net2(o), strict=True):
        assert np.allclose(a, b)
    assert np.allclose(norm2.mean, norm.mean) and float(norm2.count) == 123.0
    assert cfg2 == CFG and meta["seed"] == 7 and meta["update"] == 42


def test_old_checkpoints_get_a_clear_error(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"n_primitives": 6, "v2": True}))
    with pytest.raises(ValueError, match="before-cleanup"):
        load_checkpoint(str(tmp_path))


def test_train_saves_and_continues(tmp_path):
    ppo = PPOConfig(n_epochs=1, n_minibatches=2)
    kw = dict(n_envs=4, horizon=4, eval_every=1, n_eval=4, hidden=16, tag="t", runs_dir=str(tmp_path))
    _, _, updates, success = train(CFG, ppo, n_updates=2, **kw)
    assert updates == [1, 2] and all(0.0 <= s <= 1.0 for s in success)

    resume = str(tmp_path / "t" / "resume")
    assert can_resume(resume, CFG)
    assert not can_resume(resume, dataclasses.replace(CFG, terrain_cost=2.0))   # a different world

    _, _, updates, _ = train(CFG, ppo, n_updates=3, **kw)                       # only update 3 is left
    assert updates == [3]
    lines = (tmp_path / "t" / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(x)["step"] for x in lines] == [1, 2, 3]
    assert load_checkpoint(str(tmp_path / "t" / "ckpt"))[2]["update"] == 3
