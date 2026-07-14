"""visualize.py — WATCH a trained controller solve a maze. Saves an animated GIF you open in VSCode.

Usage:
  python -m genesis.visualize <ckpt_dir> [--fog] [--seed N] [--tries K] [--out path.gif] [--fps N]

Examples:
  python -m genesis.visualize runs/curriculum/rung4_ckpt --fog     # the curriculum agent
  python -m genesis.visualize runs/paired/protag_ckpt --fog        # the PAIRED agent

The episode config is rebuilt from the checkpoint's meta.json, so the replay matches training
exactly (grid size, fog, topologies, budget). By default it searches a few seeds for a SOLVED
episode so the GIF shows a success; with --fog you see the map reveal as the agent explores.
"""

from __future__ import annotations

import argparse
import os

import jax
import jax.numpy as jnp

from genesis.config import EnvConfig
from genesis.env import obs as obs_fn
from genesis.env import reset
from genesis.instrument import load_checkpoint
from genesis.normalizer import normalize
from genesis.primitives import action_mask, step_primitive
from genesis.render import animate_states

_NEG_INF = -1e9


def _cfg_from_meta(meta: dict) -> EnvConfig:
    """Rebuild the exact training EnvConfig from a checkpoint's meta (lists -> tuples)."""
    ecfg = dict(meta["env_cfg"])
    ecfg["topologies"] = tuple(ecfg["topologies"])
    return EnvConfig(**ecfg)


def _greedy(net, norm, state, cfg):
    prim_logits, dir_logits, _ = net(normalize(norm, obs_fn(state, cfg)))
    prim_logits = jnp.where(action_mask(state, cfg), prim_logits, _NEG_INF)
    return jnp.argmax(prim_logits), jnp.argmax(dir_logits)


def rollout_states(net, norm, cfg: EnvConfig, key):
    """Roll one greedy episode; return (list_of_states_per_step, reached)."""
    step = jax.jit(step_primitive, static_argnums=3)
    act = jax.jit(_greedy, static_argnums=3)
    state = reset(key, cfg)
    states, reached = [state], bool(jnp.all(state.agent_pos == state.goal_pos))
    for _ in range(cfg.max_steps):
        if reached:
            break
        prim, d = act(net, norm, state, cfg)
        state, reward, done = step(state, prim, d, cfg)
        states.append(state)
        if bool(done):
            reached = bool(reward > 0.0)
            break
    return states, reached


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="checkpoint dir (e.g. runs/curriculum/rung4_ckpt)")
    ap.add_argument("--fog", action="store_true", help="render the agent's-eye fog view")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tries", type=int, default=12, help="seeds to search for a SOLVED episode")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=int, default=6)
    args = ap.parse_args()

    net, norm, meta = load_checkpoint(args.ckpt)
    cfg = _cfg_from_meta(meta)

    # search a few seeds for a solved episode (nicer GIF); keep the last if none solve
    states = None
    for t in range(args.tries):
        cand, reached = rollout_states(net, norm, cfg, jax.random.PRNGKey(args.seed + t))
        states = cand
        if reached:
            print(f"solved on seed {args.seed + t} in {len(cand) - 1} steps")
            break
    else:
        print(f"no solve in {args.tries} tries; animating the last attempt ({len(states) - 1} steps)")

    out = args.out or os.path.join(os.path.dirname(args.ckpt.rstrip("/")) or ".",
                                   os.path.basename(args.ckpt.rstrip("/")) + "_episode.gif")
    tag = f"{os.path.basename(args.ckpt.rstrip('/'))}  {cfg.height}x{cfg.width}{' fog' if cfg.fog_enabled else ''}"
    animate_states(states, out, fps=args.fps, show_trail=True, show_fog=args.fog and cfg.fog_enabled,
                   title=tag)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
