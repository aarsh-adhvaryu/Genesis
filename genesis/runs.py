"""runs.py - everything a training run writes to disk, under runs/<tag>/.

  config.json, metrics.jsonl   settings, and one line of numbers per evaluation (RunLogger)
  ckpt/                        the latest controller, enough to reload and watch it
  resume/                      the full training state, so an interrupted run can continue

runs/ is git-ignored.
"""

from __future__ import annotations

import dataclasses
import json
import os

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from genesis.config import EnvConfig
from genesis.env import N_ACTIONS, obs_size
from genesis.network import ActorCritic
from genesis.normalizer import RunningNorm

RUNS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "runs")


class RunLogger:
    """Append-only metrics file. Every line is flushed, so a crash loses nothing already logged."""

    def __init__(self, tag: str, config: dict, *, runs_dir: str = RUNS_DIR):
        self.dir = os.path.join(runs_dir, tag)
        os.makedirs(self.dir, exist_ok=True)
        with open(os.path.join(self.dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2, default=list)
        self._fh = open(os.path.join(self.dir, "metrics.jsonl"), "a")

    def log(self, step: int, metrics: dict) -> None:
        rec = {"step": int(step), **{k: float(v) for k, v in metrics.items()}}
        self._fh.write(json.dumps(rec) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def _norm_arrays(norm: RunningNorm) -> dict:
    return {"mean": np.asarray(norm.mean), "var": np.asarray(norm.var),
            "count": np.asarray(norm.count)}


def _load_norm(z) -> RunningNorm:
    return RunningNorm(jnp.asarray(z["mean"]), jnp.asarray(z["var"]), jnp.asarray(z["count"]))


# ---------------------------------------------------------------- checkpoints
def save_checkpoint(ckpt_dir: str, net: ActorCritic, norm: RunningNorm, cfg: EnvConfig, *,
                    hidden: int, seed: int, update: int) -> str:
    """Save a controller with everything needed to rebuild it."""
    os.makedirs(ckpt_dir, exist_ok=True)
    eqx.tree_serialise_leaves(os.path.join(ckpt_dir, "net.eqx"), net)
    np.savez(os.path.join(ckpt_dir, "norm.npz"), **_norm_arrays(norm))
    meta = {"obs_dim": int(obs_size(cfg)), "n_actions": N_ACTIONS, "hidden": int(hidden),
            "seed": int(seed), "update": int(update), "env_cfg": dataclasses.asdict(cfg)}
    with open(os.path.join(ckpt_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=list)
    return ckpt_dir


def load_checkpoint(ckpt_dir: str):
    """Load what save_checkpoint wrote. Returns (net, norm, meta, cfg)."""
    with open(os.path.join(ckpt_dir, "meta.json")) as f:
        meta = json.load(f)
    if "n_actions" not in meta:
        raise ValueError(f"{ckpt_dir} was saved by the code before the cleanup. "
                         "Check out the git tag `before-cleanup` to load it.")
    env_cfg = dict(meta["env_cfg"])
    env_cfg["topologies"] = tuple(env_cfg["topologies"])
    cfg = EnvConfig(**env_cfg)
    skeleton = ActorCritic(meta["obs_dim"], meta["n_actions"], hidden=meta["hidden"],
                           key=jax.random.PRNGKey(0))
    net = eqx.tree_deserialise_leaves(os.path.join(ckpt_dir, "net.eqx"), skeleton)
    with np.load(os.path.join(ckpt_dir, "norm.npz")) as z:
        norm = _load_norm(z)
    return net, norm, meta, cfg


# ---------------------------------------------------------------- resume
def save_resume(resume_dir: str, net, opt_state, norm: RunningNorm, update: int, key,
                cfg: EnvConfig) -> None:
    """Save the full training state, plus the world it belongs to."""
    os.makedirs(resume_dir, exist_ok=True)
    eqx.tree_serialise_leaves(os.path.join(resume_dir, "state.eqx"), (net, opt_state))
    np.savez(os.path.join(resume_dir, "aux.npz"), update=np.int32(update), key=np.asarray(key),
             **_norm_arrays(norm))
    with open(os.path.join(resume_dir, "env_cfg.json"), "w") as f:
        json.dump(dataclasses.asdict(cfg), f, default=list)


def can_resume(resume_dir: str, cfg: EnvConfig) -> bool:
    """True if there is a saved state from the SAME world. Continuing an old controller in a changed
    world would look like training while mixing two experiments."""
    path = os.path.join(resume_dir, "env_cfg.json")
    if not os.path.exists(path):
        return False
    with open(path) as f:
        saved = json.load(f)
    return saved == json.loads(json.dumps(dataclasses.asdict(cfg), default=list))


def load_resume(resume_dir: str, net_skeleton, opt_skeleton):
    """Returns (net, opt_state, norm, update, key)."""
    net, opt_state = eqx.tree_deserialise_leaves(
        os.path.join(resume_dir, "state.eqx"), (net_skeleton, opt_skeleton))
    with np.load(os.path.join(resume_dir, "aux.npz")) as z:
        return net, opt_state, _load_norm(z), int(z["update"]), jnp.asarray(z["key"])
