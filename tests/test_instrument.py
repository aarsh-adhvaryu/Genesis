"""Tests for Phase A.5 instrumentation: checkpointing, logging, primitive-call logging, multi-seed.

The heavy multi_seed_run is exercised as ONE tiny end-to-end smoke (2 seeds x 3 updates, small env)
with runs redirected to tmp_path; the rest are fast unit checks with no training.
"""

import json
import os

import jax
import jax.numpy as jnp
import numpy as np

from genesis import instrument as I
from genesis.config import EnvConfig
from genesis.env import obs as obs_fn
from genesis.env import obs_size, reset
from genesis.network import ActorCritic
from genesis.normalizer import RunningNorm, init_norm, normalize
from genesis.ppo import PPOConfig
from genesis.primitives import N_DIRECTIONS, N_PRIMITIVES

cfg = EnvConfig(height=11, width=11)
OBS = obs_size(cfg)


def _small_net(seed=0):
    return ActorCritic(OBS, N_PRIMITIVES, N_DIRECTIONS, hidden=16, key=jax.random.PRNGKey(seed))


# --------------------------------------------------------------------------- 1. checkpoint round-trip
def test_checkpoint_roundtrip_preserves_net_and_norm(tmp_path):
    net = _small_net(1)
    norm = RunningNorm(jnp.arange(OBS, dtype=jnp.float32),          # non-trivial stats
                       jnp.arange(OBS, dtype=jnp.float32) + 2.0, jnp.float32(123.0))
    ckpt = str(tmp_path / "ck")
    I.save_checkpoint(ckpt, net, norm, hidden=16, env_cfg=cfg, ppo_cfg=PPOConfig(), seed=7, update=42)

    net2, norm2, meta = I.load_checkpoint(ckpt)
    o = jax.random.normal(jax.random.PRNGKey(9), (OBS,))
    p1, d1, v1 = net(o)
    p2, d2, v2 = net2(o)
    assert np.allclose(p1, p2) and np.allclose(d1, d2) and np.allclose(v1, v2)  # identical policy
    assert np.allclose(norm2.mean, norm.mean) and np.allclose(norm2.var, norm.var)
    assert float(norm2.count) == 123.0
    assert meta["seed"] == 7 and meta["update"] == 42 and meta["obs_dim"] == OBS


# --------------------------------------------------------------------------- 2. run logger
def test_run_logger_writes_jsonl_and_config(tmp_path):
    logger = I.RunLogger("t/seed0", {"a": 1}, use_wandb=False, runs_dir=str(tmp_path))
    logger.log(10, {"greedy_success": 0.5, "loss": 1.25})
    logger.log(20, {"greedy_success": 0.8, "loss": 0.75})
    logger.close()
    d = tmp_path / "t" / "seed0"
    assert (d / "config.json").exists()
    lines = (d / "metrics.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2
    rec = json.loads(lines[1])
    assert rec["step"] == 20 and rec["greedy_success"] == 0.8


# ------------------------------------------------------------- 3. primitive-call logging
def test_collect_primitive_episodes_shapes_and_ranges(tmp_path):
    net, norm = _small_net(2), init_norm(OBS)
    log = I.collect_primitive_episodes(net, cfg, norm, jax.random.PRNGKey(0), n_episodes=8)
    T, N = cfg.max_steps, 8
    assert log.primitive.shape == (T, N) and log.direction.shape == (T, N)
    pr, dr = np.asarray(log.primitive), np.asarray(log.direction)
    assert pr.min() >= 0 and pr.max() < N_PRIMITIVES
    assert dr.min() >= 0 and dr.max() < N_DIRECTIONS
    out = I.save_primitive_log(log, str(tmp_path / "p.npz"))
    z = np.load(out)
    assert z["primitive"].shape == (T, N) and z["done"].shape == (T, N)


# --------------------------------------------------------------------------- 4. aggregation math
def test_mean_ci95_matches_normal_approx():
    rows = np.array([[0.0, 0.4], [0.2, 0.6], [0.4, 0.8]])   # 3 seeds x 2 evals
    mean, half = I._mean_ci95(rows)
    assert np.allclose(mean, [0.2, 0.6])
    expected = 1.96 * rows.std(axis=0, ddof=1) / np.sqrt(3)
    assert np.allclose(half, expected)


def test_mean_ci95_single_seed_has_zero_ci():
    mean, half = I._mean_ci95(np.array([[0.3, 0.7]]))
    assert np.allclose(mean, [0.3, 0.7]) and np.allclose(half, [0.0, 0.0])


# --------------------------------------------------------------------------- 5. multi-seed smoke
def test_multi_seed_run_smoke(tmp_path, monkeypatch):
    """Tiny end-to-end: 2 seeds x 3 updates. Checks checkpoints, primitive logs, and aggregate land."""
    monkeypatch.setattr(I, "RUNS_DIR", str(tmp_path))
    import genesis.train as T
    monkeypatch.setattr(T, "RUNS_DIR", str(tmp_path))

    small = EnvConfig(height=11, width=11, max_steps=20, r_goal=20.0, time_penalty=0.02,
                      wall_density_max=0.10)
    summary = I.multi_seed_run(
        small, seeds=(0, 1), tag="smoke", n_envs=16, horizon=8, n_updates=3, eval_every=1,
        n_eval=16, hidden=16, anneal_lr=False)

    assert len(summary["finals"]) == 2
    assert len(summary["mean"]) == len(summary["updates"])
    base = tmp_path / "smoke"
    assert (base / "aggregate.json").exists() and (base / "aggregate_curve.png").exists()
    for s in (0, 1):
        assert (base / f"seed{s}_ckpt" / "net.eqx").exists()
        assert (base / f"seed{s}_ckpt" / "meta.json").exists()
        assert (base / f"seed{s}_primitives.npz").exists()
    # aggregate.json is self-consistent
    agg = json.loads((base / "aggregate.json").read_text())
    assert 0.0 <= agg["final_mean"] <= 1.0
