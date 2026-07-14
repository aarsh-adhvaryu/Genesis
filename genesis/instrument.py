"""instrument.py — Phase A.5 experiment instrumentation (non-negotiable for the paper).

Four pieces, all offline-first (single-GPU accessibility framing); wandb is an OPT-IN mirror:

  1. Checkpointing      save/load the controller (Equinox leaves) + RunningNorm + config/meta,
                        so any run is resumable and every paper number is regenerable.
  2. RunLogger          per-eval metrics -> runs/<tag>/metrics.jsonl (+ config.json); optional
                        wandb mirror when use_wandb=True and the package is installed.
  3. Primitive logging  per-step (primitive, direction, done, reward) over a batch of GREEDY
                        episodes -> compressed .npz. This is the raw material Experiment B mines
                        for stable multi-primitive motifs.
  4. multi_seed_run     run train_run across >=5 seeds, checkpoint + log each, aggregate the
                        greedy-success curves as mean +/- 95% CI (the headline-figure protocol).

train.py stays unaware of this module: train_run takes a duck-typed `logger` and returns
(net, norm, hist_upd, hist_succ); everything else is orchestrated here.
"""

from __future__ import annotations

import dataclasses
import json
import os
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from genesis.config import EnvConfig
from genesis.env import obs as obs_fn
from genesis.env import obs_size, reset
from genesis.network import ActorCritic
from genesis.normalizer import RunningNorm, init_norm, normalize
from genesis.primitives import N_DIRECTIONS, N_PRIMITIVES, action_mask, step_primitive
from genesis.train import RUNS_DIR

_NEG_INF = -1e9


# ------------------------------------------------------------------------- 1. checkpointing
def save_checkpoint(ckpt_dir: str, net: ActorCritic, norm: RunningNorm, *, hidden: int,
                    env_cfg: EnvConfig, ppo_cfg, seed: int, update: int) -> str:
    """Serialize a run's state into `ckpt_dir/`: net leaves + normalizer arrays + reconstruction meta.

    Layout: net.eqx (Equinox array leaves), norm.npz (mean/var/count), meta.json (everything needed
    to rebuild the ActorCritic skeleton + provenance: seed, update, env_cfg, ppo_cfg).
    """
    os.makedirs(ckpt_dir, exist_ok=True)
    eqx.tree_serialise_leaves(os.path.join(ckpt_dir, "net.eqx"), net)
    np.savez(os.path.join(ckpt_dir, "norm.npz"),
             mean=np.asarray(norm.mean), var=np.asarray(norm.var), count=np.asarray(norm.count))
    meta = {
        "obs_dim": int(obs_size(env_cfg)), "hidden": int(hidden),
        "n_primitives": N_PRIMITIVES, "n_directions": N_DIRECTIONS,
        "seed": int(seed), "update": int(update),
        "env_cfg": dataclasses.asdict(env_cfg), "ppo_cfg": dataclasses.asdict(ppo_cfg),
    }
    with open(os.path.join(ckpt_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=list)   # tuples (e.g. topologies) -> lists
    return ckpt_dir


def load_checkpoint(ckpt_dir: str):
    """Inverse of save_checkpoint. Returns (net, norm, meta). Rebuilds the ActorCritic skeleton from
    meta (shapes only; leaf values are then deserialised over it), so no training config is needed."""
    with open(os.path.join(ckpt_dir, "meta.json")) as f:
        meta = json.load(f)
    skeleton = ActorCritic(meta["obs_dim"], meta["n_primitives"], meta["n_directions"],
                           hidden=meta["hidden"], key=jax.random.PRNGKey(0))
    net = eqx.tree_deserialise_leaves(os.path.join(ckpt_dir, "net.eqx"), skeleton)
    z = np.load(os.path.join(ckpt_dir, "norm.npz"))
    norm = RunningNorm(jnp.asarray(z["mean"]), jnp.asarray(z["var"]), jnp.asarray(z["count"]))
    return net, norm, meta


# ------------------------------------------------------------------------- 2. metric logger
class RunLogger:
    """Append-only JSONL metric logger (offline-first) with an optional wandb mirror.

    Duck-typed for train_run: it only calls `.log(step, dict)`. Files land in runs/<tag>/.
    """

    def __init__(self, tag: str, config: dict, *, use_wandb: bool = False, runs_dir: str = RUNS_DIR):
        self.dir = os.path.join(runs_dir, tag)
        os.makedirs(self.dir, exist_ok=True)
        with open(os.path.join(self.dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2, default=list)
        self._fh = open(os.path.join(self.dir, "metrics.jsonl"), "a")
        self._wandb = None
        if use_wandb:
            try:
                import wandb
                self._wandb = wandb
                wandb.init(project="genesis", name=tag, config=config, dir=runs_dir, reinit=True)
            except Exception as e:  # missing pkg / no login -> degrade to local-only, don't crash a run
                print(f"[RunLogger] wandb disabled ({type(e).__name__}: {e}); logging locally only")
                self._wandb = None

    def log(self, step: int, metrics: dict) -> None:
        rec = {"step": int(step), **{k: float(v) for k, v in metrics.items()}}
        self._fh.write(json.dumps(rec) + "\n")
        self._fh.flush()
        if self._wandb is not None:
            self._wandb.log(rec, step=int(step))

    def close(self) -> None:
        self._fh.close()
        if self._wandb is not None:
            self._wandb.finish()


# ------------------------------------------------------------------ 3. primitive-call logging
class _PrimLog(NamedTuple):
    primitive: jax.Array  # (T, N)
    direction: jax.Array  # (T, N)
    done: jax.Array       # (T, N)
    reward: jax.Array     # (T, N)


def collect_primitive_episodes(net: ActorCritic, env_cfg: EnvConfig, norm: RunningNorm,
                               key: jax.Array, *, n_episodes: int) -> _PrimLog:
    """Roll `n_episodes` GREEDY episodes in parallel (deterministic = the deployed procedure) and
    record the per-step primitive/direction/done/reward as (T, N) arrays. T = env_cfg.max_steps.

    Greedy (argmax) is the canonical procedure to mine; done flags let the miner segment episodes.
    Envs that finish keep re-stepping on their terminal state (done stays True) — the miner truncates
    each column at its first done.
    """
    states = jax.vmap(reset, in_axes=(0, None))(jax.random.split(key, n_episodes), env_cfg)

    def _greedy(state):
        prim_logits, dir_logits, _ = net(normalize(norm, obs_fn(state, env_cfg)))
        prim_logits = jnp.where(action_mask(state, env_cfg), prim_logits, _NEG_INF)
        return jnp.argmax(prim_logits).astype(jnp.int32), jnp.argmax(dir_logits).astype(jnp.int32)

    def body(states, _):
        prims, dirs = jax.vmap(_greedy)(states)
        states, rewards, dones = jax.vmap(step_primitive, in_axes=(0, 0, 0, None))(
            states, prims, dirs, env_cfg)
        return states, _PrimLog(prims, dirs, dones, rewards)

    _, log = lax.scan(body, states, None, length=env_cfg.max_steps)
    return log  # each field (T, N)


def save_primitive_log(log: _PrimLog, out_path: str) -> str:
    """Write a _PrimLog to a compressed .npz (Experiment B input)."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez_compressed(
        out_path,
        primitive=np.asarray(log.primitive), direction=np.asarray(log.direction),
        done=np.asarray(log.done), reward=np.asarray(log.reward),
    )
    return out_path


# ------------------------------------------------------------------------- 4. multi-seed runner
def _mean_ci95(rows: np.ndarray):
    """Column-wise mean and 95% CI half-width (normal approx: 1.96 * std / sqrt(n)) over seeds."""
    n = rows.shape[0]
    mean = rows.mean(axis=0)
    half = 1.96 * rows.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(mean)
    return mean, half


def multi_seed_run(env_cfg: EnvConfig, ppo_cfg=None, *, seeds, tag: str, use_wandb: bool = False,
                   save_ckpt: bool = True, log_primitives: bool = True, **train_kw):
    """Run train_run across `seeds`, checkpoint + log each, aggregate greedy-success as mean+/-95%CI.

    Returns a dict: {updates, mean, ci95, per_seed_success, finals}. Also saves
    runs/<tag>/aggregate.json + runs/<tag>/aggregate_curve.png.
    """
    from genesis.ppo import PPOConfig
    from genesis.train import train_run
    ppo_cfg = ppo_cfg or PPOConfig()
    hidden = train_kw.get("hidden", 128)
    base = os.path.join(RUNS_DIR, tag)
    os.makedirs(base, exist_ok=True)

    config = {"tag": tag, "env_cfg": dataclasses.asdict(env_cfg),
              "ppo_cfg": dataclasses.asdict(ppo_cfg), "seeds": list(seeds), **{
                  k: v for k, v in train_kw.items() if isinstance(v, (int, float, str, bool))}}

    curves, finals, updates = [], [], None
    for seed in seeds:
        logger = RunLogger(f"{tag}/seed{seed}", config, use_wandb=use_wandb)
        net, norm, hist_upd, hist_succ = train_run(
            env_cfg, ppo_cfg, tag=f"{tag}_s{seed}", seed=seed, logger=logger, **train_kw)
        logger.close()
        updates = hist_upd
        curves.append(hist_succ)
        finals.append(hist_succ[-1])
        if save_ckpt:
            save_checkpoint(os.path.join(base, f"seed{seed}_ckpt"), net, norm, hidden=hidden,
                            env_cfg=env_cfg, ppo_cfg=ppo_cfg, seed=seed, update=hist_upd[-1])
        if log_primitives:
            plog = collect_primitive_episodes(net, env_cfg, norm, jax.random.PRNGKey(1000 + seed),
                                              n_episodes=train_kw.get("n_eval", 512))
            save_primitive_log(plog, os.path.join(base, f"seed{seed}_primitives.npz"))

    rows = np.array(curves)                      # (n_seeds, n_evals)
    mean, ci95 = _mean_ci95(rows)
    summary = {"updates": list(map(int, updates)), "mean": mean.tolist(), "ci95": ci95.tolist(),
               "per_seed_success": rows.tolist(), "finals": list(map(float, finals)),
               "final_mean": float(np.mean(finals)),
               "final_ci95": float(1.96 * np.std(finals, ddof=1) / np.sqrt(len(finals)))
               if len(finals) > 1 else 0.0}
    with open(os.path.join(base, "aggregate.json"), "w") as f:
        json.dump(summary, f, indent=2)

    _save_aggregate_curve(updates, mean, ci95, tag, os.path.join(base, "aggregate_curve.png"))
    print(f"[multi_seed] {tag}: final {summary['final_mean']*100:.1f}% "
          f"+/- {summary['final_ci95']*100:.1f} (95% CI, n={len(seeds)})")
    return summary


def _save_aggregate_curve(updates, mean, ci95, tag, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    u = np.asarray(updates)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(u, mean * 100, "-o", color="#2ca02c", ms=3, label="mean")
    ax.fill_between(u, (mean - ci95) * 100, (mean + ci95) * 100, color="#2ca02c", alpha=0.2,
                    label="95% CI")
    ax.set_xlabel("update"); ax.set_ylabel("greedy success %"); ax.set_ylim(0, 100)
    ax.set_title(f"GENESIS [{tag}] — {len(mean) and ''}multi-seed learning curve")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(out_path, dpi=110); plt.close(fig)
