"""train_v2.py — PPO training for the GENESIS v2 algorithm-portfolio env. Run: python -m genesis.train_v2

Reuses the v1 network / PPO update / normalizer / GAE unchanged; only the environment is swapped for
portfolio_env (Plan-A*/Dijkstra/Greedy, Follow, Sense). The action is a single primitive (the
direction head is kept at width 1 so the shared ActorCritic + PPO code works untouched — it
contributes nothing to the loss). Tracks greedy success and saves a learning curve to runs/.

Env size via env vars so the GPU load can be dialed without editing code:
    GENESIS_SIZE   grid side           (default 32; scale to 128 when the hardware is stable)
    GENESIS_ENVS   parallel envs       (default 64)
    GENESIS_UPD    PPO updates         (default 300)
"""

from __future__ import annotations

import os
import time

import distrax
import equinox as eqx
import jax
import jax.numpy as jnp
from jax import lax

from genesis.config import EnvConfig
from genesis.network import ActorCritic
from genesis.normalizer import init_norm, normalize, update_norm
from genesis.ppo import Batch, PPOConfig, make_optimizer, make_update
from genesis.portfolio_env import (N_PRIM_V2, action_mask_v2, obs_size_v2, obs_v2, reset_v2, step_v2)
from genesis.rollout import Transition, compute_gae

_NEG_INF = -1e9
RUNS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "runs")


def _policy(net, state, cfg, norm):
    o = normalize(norm, obs_v2(state, cfg))
    prim_logits, _, value = net(o)
    prim_logits = jnp.where(action_mask_v2(state, cfg), prim_logits, _NEG_INF)
    return distrax.Categorical(logits=prim_logits), value


def _greedy_action(net, state, cfg, norm):
    prim_logits, _, _ = net(normalize(norm, obs_v2(state, cfg)))
    prim_logits = jnp.where(action_mask_v2(state, cfg), prim_logits, _NEG_INF)
    return jnp.argmax(prim_logits)


def _reset_if_done(state, done, key, cfg):
    fresh = reset_v2(key, cfg)
    return jax.tree_util.tree_map(lambda cur, new: jnp.where(done, new, cur), state, fresh)


def collect_rollout_v2(net, states, key, cfg, horizon, norm):
    n = states.step_count.shape[0]

    def body(carry, _):
        states, key = carry
        key, k_prim, k_reset = jax.random.split(key, 3)
        obs_b = jax.vmap(obs_v2, in_axes=(0, None))(states, cfg)
        dist, values = jax.vmap(_policy, in_axes=(None, 0, None, None))(net, states, cfg, norm)
        prim = dist.sample(seed=k_prim)
        logp = dist.log_prob(prim)
        masks = jax.vmap(action_mask_v2, in_axes=(0, None))(states, cfg)
        nxt, rew, done = jax.vmap(step_v2, in_axes=(0, 0, None))(states, prim, cfg)
        nxt = jax.vmap(_reset_if_done, in_axes=(0, 0, 0, None))(
            nxt, done, jax.random.split(k_reset, n), cfg)
        tr = Transition(obs_b, prim, jnp.zeros_like(prim), logp, values, rew, done, masks)
        return (nxt, key), tr

    (final, key), trans = lax.scan(body, (states, key), None, length=horizon)
    fobs = jax.vmap(obs_v2, in_axes=(0, None))(final, cfg)
    _, _, last_value = jax.vmap(net)(jax.vmap(normalize, in_axes=(None, 0))(norm, fobs))
    return trans, final, last_value, key


def make_train_step(cfg, ppo_cfg, horizon, optimizer):
    update = make_update(optimizer, ppo_cfg)

    @eqx.filter_jit
    def train_step(net, opt_state, states, key, norm):
        key, k_roll, k_upd = jax.random.split(key, 3)
        trans, final, last_value, _ = collect_rollout_v2(net, states, k_roll, cfg, horizon, norm)
        norm = update_norm(norm, trans.obs.reshape(-1, trans.obs.shape[-1]))
        adv, ret = compute_gae(trans, last_value, ppo_cfg.gamma, ppo_cfg.gae_lambda)
        flat = lambda x: x.reshape((x.shape[0] * x.shape[1],) + x.shape[2:])
        batch = Batch(obs=flat(trans.obs), primitive=flat(trans.primitive),
                      direction=flat(trans.direction), log_prob=flat(trans.log_prob),
                      value=flat(trans.value), advantage=flat(adv), ret=flat(ret),
                      prim_mask=flat(trans.prim_mask))
        net, opt_state, metrics = update(net, opt_state, batch, k_upd, norm)
        diag = {"mean_reward": trans.reward.mean(), "entropy": metrics.entropy,
                "approx_kl": metrics.approx_kl}
        return net, opt_state, final, key, norm, diag

    return train_step


def make_greedy_eval(cfg, n_eval):
    @eqx.filter_jit
    def evaluate(net, key, norm):
        states = jax.vmap(reset_v2, in_axes=(0, None))(jax.random.split(key, n_eval), cfg)
        solved0 = jax.vmap(lambda s: jnp.all(s.agent_pos == s.goal_pos))(states)

        def body(carry, _):
            states, done_mask, succ = carry
            prims = jax.vmap(_greedy_action, in_axes=(None, 0, None, None))(net, states, cfg, norm)
            states, reward, done = jax.vmap(step_v2, in_axes=(0, 0, None))(states, prims, cfg)
            newly = done & (~done_mask)
            succ = succ | (newly & (reward > 0.0))
            return (states, done_mask | done, succ), None

        (_, _, succ), _ = lax.scan(body, (states, solved0, solved0), None, length=cfg.max_steps)
        return succ.mean()

    return evaluate


def train_v2(cfg, ppo_cfg=PPOConfig(), *, n_envs=64, horizon=32, n_updates=300, eval_every=10,
             n_eval=256, hidden=128, tag="v2", seed=0, resume=True, warm_start=None):
    """`warm_start`: path to a checkpoint whose WEIGHTS + normalizer are carried into this run
    (fresh optimizer + fresh LR schedule, update counter restarts). Use it to change the ENVIRONMENT
    (e.g. turn fog off) without throwing away what the agent already learned — unlike `resume`,
    which continues the same run and refuses to cross a config change."""
    os.makedirs(RUNS_DIR, exist_ok=True)
    base = os.path.join(RUNS_DIR, tag)
    os.makedirs(base, exist_ok=True)
    resume_dir = os.path.join(base, "resume")
    key = jax.random.PRNGKey(seed)
    key, k_net, k_reset = jax.random.split(key, 3)
    net = ActorCritic(obs_size_v2(cfg), N_PRIM_V2, 1, hidden=hidden, key=k_net)   # dir width 1 (unused)
    norm = init_norm(obs_size_v2(cfg))
    n_opt_steps = n_updates * ppo_cfg.n_epochs * ppo_cfg.n_minibatches
    optimizer = make_optimizer(ppo_cfg, n_opt_steps)
    opt_state = optimizer.init(eqx.filter(net, eqx.is_array))
    states = jax.vmap(reset_v2, in_axes=(0, None))(jax.random.split(k_reset, n_envs), cfg)

    start = 0
    # WARM-START: carry learned weights + obs-normalizer across an ENV change (fog on -> off, etc).
    # Optimizer/LR/update-counter start fresh so the agent can adapt, but it keeps everything it
    # learned (plan->follow composition, not idling) instead of relearning from scratch.
    if warm_start and not (resume and os.path.isdir(resume_dir)
                           and _resume_matches(resume_dir, cfg, n_updates)):
        w_net, w_norm, w_meta, _ = load_v2_checkpoint(warm_start)
        if w_meta["obs_dim"] != obs_size_v2(cfg):
            raise ValueError(f"warm-start obs_dim {w_meta['obs_dim']} != current {obs_size_v2(cfg)} "
                             "— the observation changed, weights are not transferable")
        net, norm = w_net, w_norm
        opt_state = optimizer.init(eqx.filter(net, eqx.is_array))   # fresh optimizer for the new env
        print(f"[v2] WARM-START from {warm_start} (update {w_meta['update']}): weights + normalizer "
              f"kept, fresh optimizer/LR — adapting, not relearning.", flush=True)

    if resume and os.path.isdir(resume_dir):        # continue a crashed/rebooted run...
        if _resume_matches(resume_dir, cfg, n_updates):
            net, opt_state, norm, start, key = _load_resume(resume_dir, net, opt_state)
            print(f"[v2] RESUMING from update {start} (of {n_updates}) — {resume_dir}", flush=True)
        else:                                       # ...but NOT across a config/schedule change
            print(f"[v2] config changed since the last checkpoint in {base} — starting FRESH "
                  f"(the old agent would just plateau under the new dynamics). Move/delete "
                  f"runs/{tag} to silence this.", flush=True)

    train_step = make_train_step(cfg, ppo_cfg, horizon, optimizer)
    evaluate = make_greedy_eval(cfg, n_eval)

    # metrics.jsonl (+ config.json) so the live dashboard has a curve + status line for v2 runs
    from genesis.instrument import RunLogger
    logger = RunLogger(tag, {"tag": tag, "n_envs": n_envs, "horizon": horizon, "n_updates": n_updates,
                             "hidden": hidden, "base_lr": ppo_cfg.lr, "size": cfg.height, "v2": True},
                       runs_dir=RUNS_DIR)

    def _lr_at(update):   # linear anneal used by make_optimizer: lr = base * (1 - opt_steps/total)
        frac = (update * ppo_cfg.n_epochs * ppo_cfg.n_minibatches) / max(n_opt_steps, 1)
        return ppo_cfg.lr * max(0.0, 1.0 - frac)

    print(f"GENESIS v2 [{tag}] | env {cfg.height}x{cfg.width} | {n_envs} envs x T{horizon} | "
          f"{n_updates} updates | device {jax.devices()[0].platform}")
    print(f"{'upd':>4} | {'greedy succ%':>12} | {'mean_r':>8} | {'entropy':>7} | {'lr':>8} | {'sec':>5}")
    hist_upd, hist_succ = [], []
    t0 = time.perf_counter()
    for i in range(start + 1, n_updates + 1):
        net, opt_state, states, key, norm, diag = train_step(net, opt_state, states, key, norm)
        if i % eval_every == 0 or i == 1:
            key, k_eval = jax.random.split(key)
            succ = float(evaluate(net, k_eval, norm))
            lr = _lr_at(i)
            hist_upd.append(i); hist_succ.append(succ)
            print(f"{i:>4} | {succ*100:>11.1f} | {float(diag['mean_reward']):>8.3f} | "
                  f"{float(diag['entropy']):>7.3f} | {lr:>8.2e} | {time.perf_counter()-t0:>5.1f}",
                  flush=True)
            logger.log(i, {"greedy_success": succ, "mean_reward": diag["mean_reward"],
                           "entropy": diag["entropy"], "approx_kl": diag["approx_kl"],
                           "lr": lr, "sec": time.perf_counter() - t0})
            # crash-resilient: latest agent (for watching) + full resume state, every eval
            save_v2_checkpoint(os.path.join(base, "ckpt"), net, norm, cfg, hidden, seed, i)
            _save_resume(resume_dir, net, opt_state, norm, i, key, cfg, n_updates)
    logger.close()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hist_upd, [s * 100 for s in hist_succ], "-o", color="#1f77b4", ms=3)
    ax.set_xlabel("update"); ax.set_ylabel("greedy success %"); ax.set_ylim(0, 100)
    ax.set_title(f"GENESIS v2 [{tag}]"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(RUNS_DIR, f"{tag}_curve.png"), dpi=110); plt.close(fig)
    save_v2_checkpoint(os.path.join(base, "ckpt"), net, norm, cfg, hidden, seed, n_updates)
    print(f"greedy success%: start {hist_succ[0]*100:.1f} -> final {hist_succ[-1]*100:.1f}")
    print(f"saved runs/{tag}_curve.png  |  runs/{tag}/ckpt")
    return net, norm, hist_upd, hist_succ


def _save_resume(resume_dir, net, opt_state, norm, update, key, cfg=None, n_updates=None):
    """Full training state (net + optimizer + normalizer + update + PRNG) so a reboot loses <=eval.
    Also fingerprints the env cfg + schedule so a resume across a CONFIG CHANGE is detected."""
    import dataclasses
    import json

    import numpy as np
    os.makedirs(resume_dir, exist_ok=True)
    eqx.tree_serialise_leaves(os.path.join(resume_dir, "state.eqx"), (net, opt_state))
    np.savez(os.path.join(resume_dir, "aux.npz"), update=np.int32(update), key=np.asarray(key),
             mean=np.asarray(norm.mean), var=np.asarray(norm.var), count=np.asarray(norm.count))
    if cfg is not None:
        with open(os.path.join(resume_dir, "fingerprint.json"), "w") as f:
            json.dump({"env_cfg": dataclasses.asdict(cfg), "n_updates": n_updates}, f, default=list)


def _resume_matches(resume_dir, cfg, n_updates) -> bool:
    """True iff a resume snapshot exists AND its ENV cfg matches the current run — so we never
    silently continue an OLD agent after the dynamics changed (that plateaus). Only the env cfg
    gates this; changing n_updates (run length) still resumes fine."""
    import dataclasses
    import json
    fp = os.path.join(resume_dir, "fingerprint.json")
    if not os.path.exists(fp):
        return False
    saved = json.load(open(fp)).get("env_cfg")
    cur = json.loads(json.dumps(dataclasses.asdict(cfg), default=list))
    return saved == cur


def _load_resume(resume_dir, net_sk, opt_sk):
    import numpy as np
    from genesis.normalizer import RunningNorm
    net, opt_state = eqx.tree_deserialise_leaves(os.path.join(resume_dir, "state.eqx"), (net_sk, opt_sk))
    z = np.load(os.path.join(resume_dir, "aux.npz"))
    norm = RunningNorm(jnp.asarray(z["mean"]), jnp.asarray(z["var"]), jnp.asarray(z["count"]))
    return net, opt_state, norm, int(z["update"]), jnp.asarray(z["key"])


def save_v2_checkpoint(ckpt_dir, net, norm, cfg, hidden, seed, update):
    """Serialise a v2 agent (net leaves + normalizer + meta) so it can be reloaded/visualised later."""
    import dataclasses
    import json

    import numpy as np
    os.makedirs(ckpt_dir, exist_ok=True)
    eqx.tree_serialise_leaves(os.path.join(ckpt_dir, "net.eqx"), net)
    np.savez(os.path.join(ckpt_dir, "norm.npz"), mean=np.asarray(norm.mean),
             var=np.asarray(norm.var), count=np.asarray(norm.count))
    meta = {"obs_dim": int(obs_size_v2(cfg)), "hidden": int(hidden), "n_primitives": N_PRIM_V2,
            "n_directions": 1, "seed": int(seed), "update": int(update), "v2": True,
            "env_cfg": dataclasses.asdict(cfg)}
    with open(os.path.join(ckpt_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=list)
    return ckpt_dir


def load_v2_checkpoint(ckpt_dir):
    """Inverse of save_v2_checkpoint. Returns (net, norm, meta, cfg)."""
    import json

    import numpy as np
    from genesis.normalizer import RunningNorm
    with open(os.path.join(ckpt_dir, "meta.json")) as f:
        meta = json.load(f)
    ecfg = dict(meta["env_cfg"]); ecfg["topologies"] = tuple(ecfg["topologies"])
    cfg = EnvConfig(**ecfg)
    skeleton = ActorCritic(meta["obs_dim"], meta["n_primitives"], meta["n_directions"],
                           hidden=meta["hidden"], key=jax.random.PRNGKey(0))
    net = eqx.tree_deserialise_leaves(os.path.join(ckpt_dir, "net.eqx"), skeleton)
    z = np.load(os.path.join(ckpt_dir, "norm.npz"))
    norm = RunningNorm(jnp.asarray(z["mean"]), jnp.asarray(z["var"]), jnp.asarray(z["count"]))
    return net, norm, meta, cfg


def make_env_config(size: int = 32, *, fog: bool = True, **overrides) -> EnvConfig:
    """THE v2 training world. Single source of truth: the experiment harness
    (genesis.experiments) imports this, so a headroom/baseline measurement can never
    silently drift from the config the agent was actually trained in.

    budget must BIND: b0 tuned so full Dijkstra isn't always affordable at this scale.
    r_goal scales with size to keep the reward-scaling invariant (R_goal/(max_steps*tp) in [10,50]):
    here max_steps*tp = 4*size*0.01 = 0.04*size, so r_goal=size gives ratio 25.
    topologies include comb (3): a trap family where greedy's heuristic misleads.
    weighted terrain ON: rough patches cost terrain_cost x to WALK, so a sloppy route is
    physically expensive -- the mechanism that is SUPPOSED to make careful search pay off.
    """
    base = dict(height=size, width=size, max_steps=4 * size, r_goal=float(size), time_penalty=0.01,
                shaping_coef=0.05, wall_density_max=0.15, fog_enabled=fog, b0=float(6 * size),
                topologies=(0, 1, 2, 3), floodfill_iters=4 * (size + size),
                terrain_enabled=True, terrain_cost=8.0, terrain_frac_min=0.0,
                terrain_frac_max=0.6, terrain_block=8)
    base.update(overrides)
    return EnvConfig(**base)


def main():
    size = int(os.environ.get("GENESIS_SIZE", 32))
    n_envs = int(os.environ.get("GENESIS_ENVS", 64))
    n_upd = int(os.environ.get("GENESIS_UPD", 300))
    # GENESIS_FOG=0 turns fog OFF. NOTE (2026-08-18 audit): fog OFF removes the information
    # asymmetry and measurably destroys adaptive sensing + re-planning -- see
    # docs/Audit_and_Tier1_Plan_2026-08.md. Default stays ON.
    fog = os.environ.get("GENESIS_FOG", "1") != "0"
    # GENESIS_WARM=<ckpt> carries a trained agent into the new env (weights kept, fresh optimizer).
    warm = os.environ.get("GENESIS_WARM") or None
    tag = os.environ.get("GENESIS_TAG") or f"v2_{size}{'' if fog else '_nofog'}"
    train_v2(make_env_config(size, fog=fog), n_envs=n_envs, n_updates=n_upd, tag=tag, warm_start=warm)


if __name__ == "__main__":
    main()
