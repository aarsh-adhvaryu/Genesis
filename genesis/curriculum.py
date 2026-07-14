"""curriculum.py — threshold-gated difficulty curriculum (the fix for the flat-32x32 baseline).

Motivation: flat domain randomization at 32x32 gives almost no reward signal (the goal is rarely
reached by chance), so PPO has nothing to learn from. Instead we start on EASY maps where success
is achievable, let the controller learn to reach goals and use its primitives, and only once it
crosses a success THRESHOLD do we hand it a harder rung — carrying the SAME network + optimizer +
normalizer across rungs. Each step up is small, so there's always enough success to keep learning.
This is classic curriculum learning and the stepping-stone toward the PAIRED/PLR auto-curriculum.

Difficulty ladder — GROW THE MAP starting small (11x11, which the slice proved learns to ~94%),
not "start at 32x32" (where the goal is too rarely reached to bootstrap — that fell into a
do-nothing reward trap). Crucially, obs_size is INDEPENDENT of grid H/W (patch, occupancy crop,
and primitive-history are all fixed-size; position is a normalized 2-vector), so the SAME network
carries across every rung — only the env's jitted step retraces per grid size.

    rung 0  11x11  random          light walls  fog off   learn to reach the goal at all
    rung 1  16x16  + rooms/doors   medium walls fog off   corridors, doorways
    rung 2  24x24  + mazes         medium walls fog off    real search / memory / backtrack
    rung 3  32x32  all topologies  full walls   fog off   the full static world
    rung 4  32x32  all topologies  full walls   fog ON    explore under fog (P8 / scout)

Reward: lambda_budget = 0 across the ladder (pure goal-reaching — no energy-preservation bonus,
which otherwise makes idling ~free and traps the policy in "do nothing" when the goal is rarely
reached). The budget-preservation reward is reintroduced as a LATER fine-tuning phase, once the
agent reliably navigates: reach the goal first, then learn to do it cheaply. B0 grows with the
grid so energy exhaustion never binds during navigation learning.

Graduate a rung when greedy success >= `threshold`, or force-advance at `max_updates_per_rung`
(logged as a non-mastered graduation). Reward-scaling invariant (r_goal/(max_steps*time_penalty)
in [10,50]) holds for every rung since r_goal/time_penalty/max_steps are constant.
"""

from __future__ import annotations

import dataclasses as dc
import json
import os
import time

import equinox as eqx
import jax

from genesis.config import EnvConfig
from genesis.env import obs_size, reset
from genesis.instrument import RunLogger, save_checkpoint
from genesis.network import ActorCritic
from genesis.normalizer import init_norm
from genesis.ppo import PPOConfig, make_optimizer
from genesis.primitives import N_DIRECTIONS, N_PRIMITIVES
from genesis.train import RUNS_DIR, make_greedy_eval, make_train_step

# --- the 5 rungs: a common base, then per-rung overrides. Grid H/W GROWS; obs shape stays fixed
# (grid-independent), so the network carries across rungs. lambda_budget=0 (see module docstring). ---
_BASE = dict(max_steps=256, r_goal=50.0, time_penalty=0.01, lambda_budget=0.0, wall_density_min=0.0,
             shaping_coef=0.1)   # dense "getting-warmer" reward -> gradient on every step (mazes)


def default_ladder() -> list[EnvConfig]:
    """The 5-rung grow-the-map ladder (11x11 -> full 32x32 fog world). Each rung is a full EnvConfig."""
    rungs = [
        dict(height=11, width=11, topologies=(0,),      wall_density_max=0.10, fog_enabled=False, b0=150.0),
        dict(height=16, width=16, topologies=(0, 1),    wall_density_max=0.12, fog_enabled=False, b0=200.0),
        dict(height=24, width=24, topologies=(0, 1, 2), wall_density_max=0.13, fog_enabled=False, b0=250.0),
        dict(height=32, width=32, topologies=(0, 1, 2), wall_density_max=0.15, fog_enabled=False, b0=300.0),
        dict(height=32, width=32, topologies=(0, 1, 2), wall_density_max=0.15, fog_enabled=True,  b0=300.0),
    ]
    return [EnvConfig(**_BASE, **r) for r in rungs]


def train_curriculum(levels: list[EnvConfig] | None = None, ppo_cfg: PPOConfig = PPOConfig(), *,
                     n_envs=256, horizon=32, threshold=0.75, max_updates_per_rung=400,
                     eval_every=10, n_eval=256, hidden=128, tag="curriculum", seed=0,
                     use_wandb=False):
    """Train through the difficulty ladder, graduating each rung at `threshold` greedy success.

    Carries net/opt_state/norm across rungs (constant LR — total length is data-dependent, so a
    fixed anneal schedule doesn't apply). Saves a combined curve annotated with rung boundaries,
    a per-rung checkpoint, and a summary. Returns (net, norm, history).
    """
    levels = levels or default_ladder()
    obs_dim = obs_size(levels[0])
    assert all(obs_size(c) == obs_dim for c in levels), "all rungs must share the obs shape"
    base = os.path.join(RUNS_DIR, tag)
    os.makedirs(base, exist_ok=True)

    key = jax.random.PRNGKey(seed)
    key, k_net = jax.random.split(key)
    net = ActorCritic(obs_dim, N_PRIMITIVES, N_DIRECTIONS, hidden=hidden, key=k_net)
    norm = init_norm(obs_dim)
    optimizer = make_optimizer(ppo_cfg, None)                  # constant LR across the whole ladder
    opt_state = optimizer.init(eqx.filter(net, eqx.is_array))
    logger = RunLogger(tag, {"tag": tag, "seed": seed, "threshold": threshold,
                             "levels": [dc.asdict(c) for c in levels]}, use_wandb=use_wandb)

    hist = []          # (global_update, rung, success)
    rung_bounds = []   # global_update at which each rung STARTS (for the plot)
    grad_info = []     # per-rung: (rung, updates_used, final_success, mastered)
    g = 0              # global update counter
    t0 = time.perf_counter()
    print(f"GENESIS CURRICULUM [{tag}] | {len(levels)} rungs | threshold {threshold*100:.0f}% "
          f"| cap {max_updates_per_rung}/rung | device {jax.devices()[0].platform}")

    for r, cfg in enumerate(levels):
        train_step = make_train_step(cfg, ppo_cfg, horizon, optimizer)
        evaluate = make_greedy_eval(cfg, n_eval=n_eval)
        key, k_reset, k_evalfix = jax.random.split(key, 3)
        states = jax.vmap(reset, in_axes=(0, None))(jax.random.split(k_reset, n_envs), cfg)
        rung_bounds.append(g)
        print(f"\n--- RUNG {r}: topos={cfg.topologies} wall<= {cfg.wall_density_max} "
              f"fog={cfg.fog_enabled} B0={cfg.b0} ---")
        print(f"{'g_upd':>5} | {'rung_upd':>8} | {'success%':>8} | {'entropy':>7} | {'sec':>5}")

        mastered, final_succ, u = False, 0.0, 0
        for u in range(1, max_updates_per_rung + 1):
            net, opt_state, states, key, norm, diag = train_step(net, opt_state, states, key, norm)
            g += 1
            if u % eval_every == 0 or u == 1:
                succ = float(evaluate(net, k_evalfix, norm))   # fixed eval maps per rung -> stable gate
                final_succ = succ
                hist.append((g, r, succ))
                logger.log(g, {"rung": r, "rung_update": u, "greedy_success": succ,
                               "entropy": diag["entropy"], "approx_kl": diag["approx_kl"],
                               "loss": diag["loss"]})
                print(f"{g:>5} | {u:>8} | {succ*100:>7.1f} | {float(diag['entropy']):>7.3f} | "
                      f"{time.perf_counter()-t0:>5.1f}")
                if succ >= threshold:
                    mastered = True
                    break

        grad_info.append({"rung": r, "updates": u, "final_success": final_succ, "mastered": mastered})
        save_checkpoint(os.path.join(base, f"rung{r}_ckpt"), net, norm, hidden=hidden,
                        env_cfg=cfg, ppo_cfg=ppo_cfg, seed=seed, update=g)
        print(f"  -> rung {r} {'MASTERED' if mastered else 'capped (not mastered)'} "
              f"at {final_succ*100:.1f}% after {u} updates")

    logger.close()
    summary = {"tag": tag, "seed": seed, "threshold": threshold, "rungs": grad_info,
               "final_rung_success": grad_info[-1]["final_success"],
               "all_mastered": all(gi["mastered"] for gi in grad_info)}
    with open(os.path.join(base, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    _save_curriculum_curve(hist, rung_bounds, tag, os.path.join(base, "curriculum_curve.png"))
    print(f"\n[curriculum] final rung success {summary['final_rung_success']*100:.1f}% | "
          f"all mastered: {summary['all_mastered']}")
    return net, norm, hist


def _save_curriculum_curve(hist, rung_bounds, tag, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gs = [h[0] for h in hist]
    ss = [h[2] * 100 for h in hist]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(gs, ss, "-o", color="#2ca02c", ms=2)
    for b in rung_bounds[1:]:
        ax.axvline(b, color="0.6", ls="--", lw=1)
    for r, b in enumerate(rung_bounds):
        ax.text(b, 96, f"R{r}", color="0.35", fontsize=8, ha="left", va="top")
    ax.set_xlabel("global update"); ax.set_ylabel("greedy success %"); ax.set_ylim(0, 100)
    ax.set_title(f"GENESIS curriculum [{tag}] — success across difficulty rungs")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=110); plt.close(fig)


def main():
    train_curriculum(tag="curriculum")


if __name__ == "__main__":
    main()
