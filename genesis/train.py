"""train.py - train the controller with PPO.   python -m genesis.train

Settings are environment variables:
    GENESIS_SIZE   side of the map        (default 32)
    GENESIS_ENVS   parallel worlds        (default 64)
    GENESIS_UPD    PPO updates            (default 300)
    GENESIS_FOG    0 turns fog off        (default on)
    GENESIS_TAG    name of the run        (default <size>, or <size>_nofog)
    GENESIS_WARM   checkpoint to start from: keeps its weights, restarts the optimizer

The run is saved to runs/<tag>/ at every evaluation. Running the same command again continues it.
"""

from __future__ import annotations

import os
import time

import distrax
import equinox as eqx
import jax
import jax.numpy as jnp
from jax import lax

from genesis.config import EnvConfig, make_env_config
from genesis.env import N_ACTIONS, action_mask, obs, obs_size, reset, step
from genesis.network import ActorCritic
from genesis.normalizer import init_norm, normalize, update_norm
from genesis.ppo import (
    ILLEGAL,
    Batch,
    PPOConfig,
    Transition,
    compute_gae,
    make_optimizer,
    make_update,
)
from genesis.runs import (
    RUNS_DIR,
    RunLogger,
    can_resume,
    load_checkpoint,
    load_resume,
    save_checkpoint,
    save_resume,
)


def _policy(net, state, cfg, norm):
    """One world -> (distribution over legal actions, value)."""
    logits, value = net(normalize(norm, obs(state, cfg)))
    return distrax.Categorical(logits=jnp.where(action_mask(state, cfg), logits, ILLEGAL)), value


def greedy_action(net, state, cfg, norm):
    """The controller's favourite legal action (used for evaluation and replays)."""
    logits, _ = net(normalize(norm, obs(state, cfg)))
    return jnp.argmax(jnp.where(action_mask(state, cfg), logits, ILLEGAL)).astype(jnp.int32)


def _reset_if_done(state, done, key, cfg):
    fresh = reset(key, cfg)
    return jax.tree_util.tree_map(lambda cur, new: jnp.where(done, new, cur), state, fresh)


def collect_rollout(net, states, key, cfg, horizon, norm):
    """Run every world for `horizon` steps, starting a new map whenever an episode ends.
    Returns (transitions (T, N), final states, value of the final states)."""
    n = states.step_count.shape[0]

    def body(carry, _):
        states, key = carry
        key, k_act, k_reset = jax.random.split(key, 3)
        o = jax.vmap(obs, in_axes=(0, None))(states, cfg)
        dist, values = jax.vmap(_policy, in_axes=(None, 0, None, None))(net, states, cfg, norm)
        actions = dist.sample(seed=k_act)
        log_probs = dist.log_prob(actions)
        masks = jax.vmap(action_mask, in_axes=(0, None))(states, cfg)
        nxt, rewards, dones = jax.vmap(step, in_axes=(0, 0, None))(states, actions, cfg)
        nxt = jax.vmap(_reset_if_done, in_axes=(0, 0, 0, None))(
            nxt, dones, jax.random.split(k_reset, n), cfg)
        return (nxt, key), Transition(o, actions, log_probs, values, rewards, dones, masks)

    (final, _), transitions = lax.scan(body, (states, key), None, length=horizon)
    final_obs = jax.vmap(obs, in_axes=(0, None))(final, cfg)
    _, last_value = jax.vmap(net)(normalize(norm, final_obs))
    return transitions, final, last_value


def make_train_step(cfg: EnvConfig, ppo_cfg: PPOConfig, horizon: int, optimizer):
    """One compiled PPO iteration: collect experience, compute advantages, update the network."""
    update = make_update(optimizer, ppo_cfg)

    def flat(x):
        return x.reshape((x.shape[0] * x.shape[1],) + x.shape[2:])

    @eqx.filter_jit
    def train_step(net, opt_state, states, key, norm):
        key, k_roll, k_upd = jax.random.split(key, 3)
        tr, final, last_value = collect_rollout(net, states, k_roll, cfg, horizon, norm)
        norm = update_norm(norm, flat(tr.obs))
        adv, ret = compute_gae(tr, last_value, ppo_cfg.gamma, ppo_cfg.gae_lambda)
        batch = Batch(obs=flat(tr.obs), action=flat(tr.action), log_prob=flat(tr.log_prob),
                      value=flat(tr.value), advantage=flat(adv), ret=flat(ret), mask=flat(tr.mask))
        net, opt_state, metrics = update(net, opt_state, batch, k_upd, norm)
        diag = {"mean_reward": tr.reward.mean(), "entropy": metrics.entropy,
                "approx_kl": metrics.approx_kl}
        return net, opt_state, final, key, norm, diag

    return train_step


def make_greedy_eval(cfg: EnvConfig, n_eval: int):
    """Compiled evaluation: share of `n_eval` new maps solved when always taking the best action."""

    @eqx.filter_jit
    def evaluate(net, key, norm):
        states = jax.vmap(reset, in_axes=(0, None))(jax.random.split(key, n_eval), cfg)
        solved0 = jax.vmap(lambda s: jnp.all(s.agent_pos == s.goal_pos))(states)

        def body(carry, _):
            states, finished, solved = carry
            actions = jax.vmap(greedy_action, in_axes=(None, 0, None, None))(net, states, cfg, norm)
            states, reward, done = jax.vmap(step, in_axes=(0, 0, None))(states, actions, cfg)
            solved = solved | (done & (~finished) & (reward > 0.0))
            return (states, finished | done, solved), None

        (_, _, solved), _ = lax.scan(body, (states, solved0, solved0), None, length=cfg.max_steps)
        return solved.mean()

    return evaluate


def train(cfg: EnvConfig, ppo_cfg: PPOConfig | None = None, *, n_envs: int = 64, horizon: int = 32,
          n_updates: int = 300, eval_every: int = 10, n_eval: int = 256, hidden: int = 128,
          tag: str = "run", seed: int = 0, resume: bool = True, warm_start: str | None = None,
          runs_dir: str = RUNS_DIR):
    """Train a controller. Returns (net, norm, updates evaluated, success at each).

    `resume` continues an interrupted run in the same world. `warm_start` is for a CHANGED world: it
    keeps a checkpoint's weights and observation statistics but restarts everything else.
    """
    ppo_cfg = ppo_cfg or PPOConfig()
    base = os.path.join(runs_dir, tag)
    ckpt_dir, resume_dir = os.path.join(base, "ckpt"), os.path.join(base, "resume")
    os.makedirs(base, exist_ok=True)

    key, k_net, k_reset = jax.random.split(jax.random.PRNGKey(seed), 3)
    net = ActorCritic(obs_size(cfg), N_ACTIONS, hidden=hidden, key=k_net)
    norm = init_norm(obs_size(cfg))
    steps_per_update = ppo_cfg.n_epochs * ppo_cfg.n_minibatches
    optimizer = make_optimizer(ppo_cfg, n_updates * steps_per_update)
    opt_state = optimizer.init(eqx.filter(net, eqx.is_array))
    states = jax.vmap(reset, in_axes=(0, None))(jax.random.split(k_reset, n_envs), cfg)

    start = 0
    if resume and can_resume(resume_dir, cfg):
        net, opt_state, norm, start, key = load_resume(resume_dir, net, opt_state)
        print(f"continuing {base} from update {start} of {n_updates}", flush=True)
    elif warm_start:
        net, norm, meta, _ = load_checkpoint(warm_start)
        if meta["obs_dim"] != obs_size(cfg):
            raise ValueError(f"{warm_start} expects {meta['obs_dim']} inputs but this world gives "
                             f"{obs_size(cfg)}, so its weights cannot be reused")
        opt_state = optimizer.init(eqx.filter(net, eqx.is_array))
        print(f"starting from the weights in {warm_start}", flush=True)
    elif resume and os.path.isdir(resume_dir):
        print(f"{base} holds a run from a different world; starting fresh", flush=True)

    train_step = make_train_step(cfg, ppo_cfg, horizon, optimizer)
    evaluate = make_greedy_eval(cfg, n_eval)
    logger = RunLogger(tag, {"tag": tag, "size": cfg.height, "n_envs": n_envs, "horizon": horizon,
                             "n_updates": n_updates, "hidden": hidden, "base_lr": ppo_cfg.lr,
                             "seed": seed}, runs_dir=runs_dir)

    print(f"GENESIS [{tag}] {cfg.height}x{cfg.width} | {n_envs} worlds x {horizon} steps | "
          f"{n_updates} updates | {jax.devices()[0].platform}")
    print(f"{'upd':>5} | {'success %':>9} | {'reward':>8} | {'entropy':>7} | {'lr':>8} | {'sec':>6}")
    updates, success = [], []
    t0 = time.perf_counter()
    for i in range(start + 1, n_updates + 1):
        net, opt_state, states, key, norm, diag = train_step(net, opt_state, states, key, norm)
        if i % eval_every == 0 or i == 1 or i == n_updates:
            key, k_eval = jax.random.split(key)
            succ = float(evaluate(net, k_eval, norm))
            lr = ppo_cfg.lr * (1.0 - i / n_updates)      # same straight line down as make_optimizer
            sec = time.perf_counter() - t0
            updates.append(i)
            success.append(succ)
            print(f"{i:>5} | {succ * 100:>9.1f} | {float(diag['mean_reward']):>8.3f} | "
                  f"{float(diag['entropy']):>7.3f} | {lr:>8.2e} | {sec:>6.1f}", flush=True)
            logger.log(i, {"success": succ, **diag, "lr": lr, "sec": sec})
            save_checkpoint(ckpt_dir, net, norm, cfg, hidden=hidden, seed=seed, update=i)
            save_resume(resume_dir, net, opt_state, norm, i, key, cfg)
    logger.close()
    if success:
        print(f"success: {success[0] * 100:.1f}% -> {success[-1] * 100:.1f}%   saved in {base}")
    else:
        print(f"nothing left to do: {base} already has {start} updates")
    return net, norm, updates, success


def main():
    size = int(os.environ.get("GENESIS_SIZE", 32))
    fog = os.environ.get("GENESIS_FOG", "1") != "0"
    train(make_env_config(size, fog=fog),
          n_envs=int(os.environ.get("GENESIS_ENVS", 64)),
          n_updates=int(os.environ.get("GENESIS_UPD", 300)),
          tag=os.environ.get("GENESIS_TAG") or f"{size}{'' if fog else '_nofog'}",
          warm_start=os.environ.get("GENESIS_WARM") or None)


if __name__ == "__main__":
    main()
