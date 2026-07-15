"""paired.py — PAIRED adversarial curriculum (Phase B.2). UNIT 1: the Adversary.

PAIRED has three players: the PROTAGONIST (our controller, the one we ship), an ANTAGONIST (a second
controller, same 13-primitive action space, that shows a map IS solvable), and the ADVERSARY (a map
DESIGNER) trained to maximize REGRET = R_antagonist − R_protagonist. Regret peaks on maps that are
solvable (antagonist wins) but just past the protagonist's reach (protagonist fails) — an automatic
curriculum at exactly the right difficulty. (Locked: keep all three; do NOT two-player-simplify.)

This module's UNIT 1 is the Adversary. Per the design decision it is a DIRECT learnable distribution
over the 6 GenParams difficulty knobs (no input) — the simplest, most stable form, and expressive
enough for a 6-D output. It is a drop-in learnable replacement for generate.sample_gen_params, bounded
to the SAME cfg ranges so every proposed map stays solvable-by-construction.

Sampling factorizes into independent components, so the total score-function log-prob (for REINFORCE
on regret) is the sum of the parts:
    topology ~ Categorical(topo_logits)           over cfg.topologies
    n_rooms  ~ Categorical(nroom_logits)          over cfg.n_rooms_min..max
    z[4]     ~ Normal(cont_loc, exp(cont_log_scale))   latent for the 4 continuous knobs,
    knob     = lo + (hi-lo)*sigmoid(z)            deterministic squash into each cfg range
The squash is part of the (non-differentiable) map build, so the randomness — hence the log-prob we
differentiate — lives in the latent z; REINFORCE needs no gradient through the environment.
"""

from __future__ import annotations

import json
import os
from typing import NamedTuple

import distrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from genesis.config import EnvConfig
from genesis.env import obs as obs_fn
from genesis.generate import GenParams, build_from_params
from genesis.normalizer import RunningNorm, init_norm, normalize, update_norm
from genesis.ppo import Batch, PPOConfig, make_optimizer, make_update
from genesis.primitives import step_primitive
from genesis.rollout import Transition, _policy, compute_gae
from genesis.train import _greedy_action

# the 4 continuous knobs, in order, with the cfg (min,max) attr names that bound each one
_CONT_KNOBS = ("wall_density", "door_prob", "maze_bias", "braid_p")
_CONT_RANGES = (
    ("wall_density_min", "wall_density_max"),
    ("door_prob_min", "door_prob_max"),
    ("maze_bias_min", "maze_bias_max"),
    ("braid_min", "braid_max"),
)


class Adversary(eqx.Module):
    """A learnable distribution over GenParams (the map-difficulty knobs). Trained by REINFORCE on
    regret. Field shapes are fixed by cfg (how many topologies / room-counts are allowed)."""

    topo_logits: jax.Array       # (n_topologies,)  categorical over cfg.topologies
    nroom_logits: jax.Array      # (n_room_choices,) categorical over n_rooms_min..n_rooms_max
    cont_loc: jax.Array          # (4,) latent means for the continuous knobs
    cont_log_scale: jax.Array    # (4,) latent log-stds (sampling spread)


def make_adversary(cfg: EnvConfig, key: jax.Array) -> Adversary:
    """Fresh adversary: uniform over the allowed topologies/room-counts, mid-range knobs, unit spread.

    cont_loc=0 -> sigmoid(0)=0.5 -> the MIDPOINT of each knob range; cont_log_scale=0 -> std 1.
    """
    del key  # deterministic init; keeps the signature parallel to the network builders
    n_topo = len(cfg.topologies)
    n_rooms = cfg.n_rooms_max - cfg.n_rooms_min + 1
    return Adversary(
        topo_logits=jnp.zeros(n_topo),
        nroom_logits=jnp.zeros(n_rooms),
        cont_loc=jnp.zeros(len(_CONT_KNOBS)),
        cont_log_scale=jnp.zeros(len(_CONT_KNOBS)),
    )


def _squash(z: jax.Array, lo: float, hi: float) -> jax.Array:
    """Map an unconstrained latent to the knob's [lo, hi] range via a logistic squash."""
    return lo + (hi - lo) * jax.nn.sigmoid(z)


class Actions(NamedTuple):
    """The adversary's raw sampled action — held FIXED when we later differentiate its log-prob.

    (Critical for correct REINFORCE: the continuous latent z is reparameterized, so re-sampling it
    under the gradient would give a pathwise gradient, not the score-function one. We sample once,
    treat z as a constant, and differentiate log_prob_actions w.r.t. the adversary params only.)"""

    ti: jax.Array   # () topology index into cfg.topologies
    ni: jax.Array   # () n_rooms index (0 -> n_rooms_min)
    z: jax.Array    # (4,) continuous latent for the knobs


def _genparams_from_actions(actions: Actions, cfg: EnvConfig) -> GenParams:
    """Deterministically build a (bounded, solvable) GenParams from a raw action."""
    knobs = {name: _squash(actions.z[i], getattr(cfg, lo), getattr(cfg, hi))
             for i, (name, (lo, hi)) in enumerate(zip(_CONT_KNOBS, _CONT_RANGES))}
    return GenParams(
        topology=jnp.asarray(cfg.topologies, dtype=jnp.int32)[actions.ti],
        n_rooms=(cfg.n_rooms_min + actions.ni).astype(jnp.int32),
        wall_density=knobs["wall_density"], door_prob=knobs["door_prob"],
        maze_bias=knobs["maze_bias"], braid_p=knobs["braid_p"],
    )


def sample_actions(adv: Adversary, key: jax.Array, cfg: EnvConfig):
    """Draw one raw action (and its GenParams). z is reparameterized here but is treated as a fixed
    constant downstream — differentiate log_prob_actions, never this."""
    k_t, k_n, k_c = jax.random.split(key, 3)
    ti = distrax.Categorical(logits=adv.topo_logits).sample(seed=k_t)
    ni = distrax.Categorical(logits=adv.nroom_logits).sample(seed=k_n)
    z = adv.cont_loc + jnp.exp(adv.cont_log_scale) * jax.random.normal(k_c, adv.cont_loc.shape)
    actions = Actions(ti=ti, ni=ni, z=jax.lax.stop_gradient(z))
    return actions, _genparams_from_actions(actions, cfg)


def log_prob_actions(adv: Adversary, actions: Actions) -> jax.Array:
    """Score-function log-density of a FIXED action under the current adversary — the REINFORCE term.
    Differentiable w.r.t. the adversary params; `actions` are constants."""
    lp = distrax.Categorical(logits=adv.topo_logits).log_prob(actions.ti)
    lp += distrax.Categorical(logits=adv.nroom_logits).log_prob(actions.ni)
    lp += distrax.Normal(adv.cont_loc, jnp.exp(adv.cont_log_scale)).log_prob(actions.z).sum()
    return lp


def sample(adv: Adversary, key: jax.Array, cfg: EnvConfig):
    """Convenience: sample one GenParams + its log_prob (built on sample_actions/log_prob_actions)."""
    actions, gp = sample_actions(adv, key, cfg)
    return gp, log_prob_actions(adv, actions)


def sample_batch(adv: Adversary, key: jax.Array, cfg: EnvConfig, n: int):
    """Propose `n` maps at once. Returns (GenParams batched on leading axis n, log_prob (n,))."""
    keys = jax.random.split(key, n)
    return jax.vmap(sample, in_axes=(None, 0, None))(adv, keys, cfg)


def sample_actions_batch(adv: Adversary, key: jax.Array, cfg: EnvConfig, n: int):
    """Batched sample_actions -> (Actions batched on n, GenParams batched on n)."""
    keys = jax.random.split(key, n)
    return jax.vmap(sample_actions, in_axes=(None, 0, None))(adv, keys, cfg)


# ------------------------------------------------------------------------- UNIT 2: regret evaluation
def _greedy_returns(net, states, cfg: EnvConfig, norm):
    """Play ONE greedy episode per env FROM the given states (no reset). Returns per-env
    (total_reward (B,), success (B,)). Reward accrues only until each env is first done."""
    B = states.step_count.shape[0]
    solved0 = jax.vmap(lambda s: jnp.all(s.agent_pos == s.goal_pos))(states)   # degenerate starts

    def body(carry, _):
        states, done_mask, ret, succ = carry
        prims, dirs = jax.vmap(_greedy_action, in_axes=(None, 0, None, None))(net, states, cfg, norm)
        states, reward, done = jax.vmap(step_primitive, in_axes=(0, 0, 0, None))(
            states, prims, dirs, cfg)
        active = ~done_mask
        ret = ret + jnp.where(active, reward, 0.0)                 # stop accumulating once done
        newly = done & active
        succ = succ | (newly & (reward > 0.0))                    # count each episode once
        return (states, done_mask | done, ret, succ), None

    init = (states, solved0, jnp.zeros(B), solved0)
    (_, _, ret, succ), _ = jax.lax.scan(body, init, None, length=cfg.max_steps)
    return ret, succ.astype(jnp.float32)


def regret_eval(protag, antag, gen_params: GenParams, cfg: EnvConfig, norm_p, norm_a, key: jax.Array):
    """Per-map regret on the adversary's proposals. Builds each map ONCE (same key for both agents
    -> identical maps -> a fair comparison), plays both greedily, and returns

        regret_i = max(0, R_antagonist_i − R_protagonist_i)     (the adversary's per-map reward)

    plus each agent's returns/successes for logging. Regret peaks where the antagonist solves the map
    but the protagonist does not — solvable yet just past the protagonist's reach.
    """
    B = gen_params.topology.shape[0]
    keys = jax.random.split(key, B)
    states = jax.vmap(build_from_params, in_axes=(0, 0, None))(keys, gen_params, cfg)
    ret_p, succ_p = _greedy_returns(protag, states, cfg, norm_p)
    ret_a, succ_a = _greedy_returns(antag, states, cfg, norm_a)
    regret = jnp.maximum(0.0, ret_a - ret_p)
    return {"regret": regret, "ret_p": ret_p, "ret_a": ret_a, "succ_p": succ_p, "succ_a": succ_a}


# ----------------------------------------------------------- UNIT 3: PAIRED training loop
def _reset_if_done_paired(state, done, key, gen_params: GenParams, cfg: EnvConfig):
    """Reset a finished env to a fresh layout of ITS OWN GenParams (same difficulty), not a DR map."""
    fresh = build_from_params(key, gen_params, cfg)
    return jax.tree_util.tree_map(lambda cur, new: jnp.where(done, new, cur), state, fresh)


def collect_rollout_paired(net, states, gen_params: GenParams, key, cfg: EnvConfig, horizon, norm):
    """Like rollout.collect_rollout, but auto-resets finished envs to the ADVERSARY's per-env maps
    (build_from_params) instead of the domain-randomization sampler — so the agent trains on the
    adversary's curriculum. Returns (transitions[T,N], final_states, last_value[N], key)."""
    n = states.step_count.shape[0]

    def body(carry, _):
        states, key = carry
        key, k_prim, k_dir, k_reset = jax.random.split(key, 4)
        obs_b = jax.vmap(obs_fn, in_axes=(0, None))(states, cfg)
        prim_dist, dir_dist, values, masks = jax.vmap(_policy, in_axes=(None, 0, None, None))(
            net, states, cfg, norm)
        prims = prim_dist.sample(seed=k_prim)
        dirs = dir_dist.sample(seed=k_dir)
        logp = prim_dist.log_prob(prims) + dir_dist.log_prob(dirs)
        next_states, rewards, dones = jax.vmap(step_primitive, in_axes=(0, 0, 0, None))(
            states, prims, dirs, cfg)
        next_states = jax.vmap(_reset_if_done_paired, in_axes=(0, 0, 0, 0, None))(
            next_states, dones, jax.random.split(k_reset, n), gen_params, cfg)
        return (next_states, key), Transition(obs_b, prims, dirs, logp, values, rewards, dones, masks)

    (final_states, key), transitions = jax.lax.scan(body, (states, key), None, length=horizon)
    final_obs = jax.vmap(obs_fn, in_axes=(0, None))(final_states, cfg)
    _, _, last_value = jax.vmap(net)(jax.vmap(normalize, in_axes=(None, 0))(norm, final_obs))
    return transitions, final_states, last_value, key


def _flat(x):
    return x.reshape((x.shape[0] * x.shape[1],) + x.shape[2:])   # (T,N,..) -> (T*N,..)


def agent_update(net, opt_state, states, gen_params, key, cfg, horizon, ppo_cfg, update_fn, norm):
    """One PPO update for a single agent on the adversary's maps. Returns
    (net, opt_state, final_states, norm, diag)."""
    key, k_roll, k_upd = jax.random.split(key, 3)
    trans, final_states, last_value, _ = collect_rollout_paired(
        net, states, gen_params, k_roll, cfg, horizon, norm)
    norm = update_norm(norm, trans.obs.reshape(-1, trans.obs.shape[-1]))
    adv, ret = compute_gae(trans, last_value, ppo_cfg.gamma, ppo_cfg.gae_lambda)
    batch = Batch(obs=_flat(trans.obs), primitive=_flat(trans.primitive), direction=_flat(trans.direction),
                  log_prob=_flat(trans.log_prob), value=_flat(trans.value), advantage=_flat(adv),
                  ret=_flat(ret), prim_mask=_flat(trans.prim_mask))
    net, opt_state, metrics = update_fn(net, opt_state, batch, k_upd, norm)
    diag = {"mean_reward": trans.reward.mean(), "entropy": metrics.entropy}
    return net, opt_state, final_states, norm, diag


def adversary_update(adv: Adversary, opt_state, actions: Actions, regret, optimizer):
    """REINFORCE step: maximize E[regret] over proposed maps. With a mean-regret baseline b,

        loss = − mean_i  log pi_adv(action_i) · (regret_i − b)

    Higher-than-average-regret maps get their log-prob pushed up. Returns (adv, opt_state, loss)."""
    baseline = regret.mean()
    signal = jax.lax.stop_gradient(regret - baseline)

    def loss_fn(a):
        logps = jax.vmap(log_prob_actions, in_axes=(None, 0))(a, actions)   # (N,)
        return -(logps * signal).mean()

    loss, grads = eqx.filter_value_and_grad(loss_fn)(adv)
    updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(adv, eqx.is_array))
    adv = eqx.apply_updates(adv, updates)
    return adv, opt_state, loss


def _norm_arrays(prefix, norm):
    return {f"{prefix}_mean": np.asarray(norm.mean), f"{prefix}_var": np.asarray(norm.var),
            f"{prefix}_count": np.asarray(norm.count)}


def save_paired_state(resume_dir, *, protag, antag, adv, opts, norm_p, norm_a, it, key, meta):
    """Serialize the FULL PAIRED training state so a crashed/rebooted run can continue exactly:
    all three players (protag/antag/adv), their optimizer states, both normalizers, the iteration
    counter and the PRNG key. Written every eval alongside the plain protagonist checkpoint."""
    os.makedirs(resume_dir, exist_ok=True)
    eqx.tree_serialise_leaves(os.path.join(resume_dir, "protag.eqx"), protag)
    eqx.tree_serialise_leaves(os.path.join(resume_dir, "antag.eqx"), antag)
    eqx.tree_serialise_leaves(os.path.join(resume_dir, "adv.eqx"), adv)
    eqx.tree_serialise_leaves(os.path.join(resume_dir, "opt.eqx"), opts)   # (opt_p, opt_a, opt_adv)
    np.savez(os.path.join(resume_dir, "aux.npz"), it=np.int32(it), key=np.asarray(key),
             **_norm_arrays("np", norm_p), **_norm_arrays("na", norm_a))
    with open(os.path.join(resume_dir, "meta.json"), "w") as f:
        json.dump(meta, f, default=list)


def load_paired_state(resume_dir, *, protag_sk, antag_sk, adv_sk, opt_sk):
    """Inverse of save_paired_state, deserialising over freshly-built skeletons. Returns
    (protag, antag, adv, opts, norm_p, norm_a, it, key)."""
    protag = eqx.tree_deserialise_leaves(os.path.join(resume_dir, "protag.eqx"), protag_sk)
    antag = eqx.tree_deserialise_leaves(os.path.join(resume_dir, "antag.eqx"), antag_sk)
    adv = eqx.tree_deserialise_leaves(os.path.join(resume_dir, "adv.eqx"), adv_sk)
    opts = eqx.tree_deserialise_leaves(os.path.join(resume_dir, "opt.eqx"), opt_sk)
    z = np.load(os.path.join(resume_dir, "aux.npz"))
    norm_p = RunningNorm(jnp.asarray(z["np_mean"]), jnp.asarray(z["np_var"]), jnp.asarray(z["np_count"]))
    norm_a = RunningNorm(jnp.asarray(z["na_mean"]), jnp.asarray(z["na_var"]), jnp.asarray(z["na_count"]))
    return protag, antag, adv, opts, norm_p, norm_a, int(z["it"]), jnp.asarray(z["key"])


def train_paired(cfg: EnvConfig, ppo_cfg: PPOConfig = PPOConfig(), *, warm_start_ckpt=None,
                 n_envs=256, horizon=32, n_iters=400, warmup_iters=40, adv_lr=1e-2,
                 eval_every=10, n_eval=256, hidden=128, tag="paired", seed=0, use_wandb=False,
                 resume=True):
    """The PAIRED loop. Each iteration: the adversary proposes n_envs maps; protagonist AND antagonist
    each take a PPO update training on those maps; then (after `warmup_iters`) regret is measured and
    the adversary takes a REINFORCE step toward higher-regret maps. Protagonist + antagonist are
    warm-started from `warm_start_ckpt` (the curriculum's competent net) so PAIRED begins with capable
    agents and the protagonist keeps its confidence. Tracks protagonist greedy success on cfg maps.
    """
    import os
    import time

    from genesis.env import obs_size
    from genesis.instrument import RunLogger, load_checkpoint, save_checkpoint
    from genesis.train import RUNS_DIR, make_greedy_eval

    obs_dim = obs_size(cfg)
    key = jax.random.PRNGKey(seed)
    start_iter = 0

    # --- protagonist + antagonist: warm-start from the curriculum checkpoint if given ---
    if warm_start_ckpt is not None:
        protag, norm_p, _ = load_checkpoint(warm_start_ckpt)
        antag, norm_a, _ = load_checkpoint(warm_start_ckpt)
    else:
        from genesis.network import ActorCritic
        from genesis.primitives import N_DIRECTIONS, N_PRIMITIVES
        key, kp, ka = jax.random.split(key, 3)
        protag = ActorCritic(obs_dim, N_PRIMITIVES, N_DIRECTIONS, hidden=hidden, key=kp)
        antag = ActorCritic(obs_dim, N_PRIMITIVES, N_DIRECTIONS, hidden=hidden, key=ka)
        norm_p, norm_a = init_norm(obs_dim), init_norm(obs_dim)

    optimizer = make_optimizer(ppo_cfg, None)            # constant LR; shared config, per-agent state
    opt_p = optimizer.init(eqx.filter(protag, eqx.is_array))
    opt_a = optimizer.init(eqx.filter(antag, eqx.is_array))
    update_fn = make_update(optimizer, ppo_cfg)

    adv = make_adversary(cfg, key)
    adv_opt = optax.adam(adv_lr)
    opt_adv = adv_opt.init(eqx.filter(adv, eqx.is_array))

    @eqx.filter_jit
    def agent_step(net, opt_state, states, gen_params, key, norm):
        return agent_update(net, opt_state, states, gen_params, key, cfg, horizon, ppo_cfg,
                            update_fn, norm)

    regret_jit = eqx.filter_jit(regret_eval)
    adv_step = eqx.filter_jit(lambda a, o, acts, reg: adversary_update(a, o, acts, reg, adv_opt))
    evaluate = make_greedy_eval(cfg, n_eval=n_eval)

    base = os.path.join(RUNS_DIR, tag)
    os.makedirs(base, exist_ok=True)
    resume_dir = os.path.join(base, "resume")
    resume_meta = {"obs_dim": obs_dim, "hidden": hidden, "seed": seed,
                   "env_cfg": __import__("dataclasses").asdict(cfg),
                   "ppo_cfg": __import__("dataclasses").asdict(ppo_cfg)}

    # --- true resume: continue a crashed/rebooted run from its last full-state snapshot ---
    if resume and os.path.isdir(resume_dir):
        protag, antag, adv, (opt_p, opt_a, opt_adv), norm_p, norm_a, start_iter, key = \
            load_paired_state(resume_dir, protag_sk=protag, antag_sk=antag, adv_sk=adv,
                              opt_sk=(opt_p, opt_a, opt_adv))
        print(f"[paired] RESUMING from iter {start_iter} (of {n_iters}) — {resume_dir}")

    logger = RunLogger(tag, {"tag": tag, "seed": seed, "warm_start": bool(warm_start_ckpt),
                             "warmup_iters": warmup_iters, "adv_lr": adv_lr,
                             "n_envs": n_envs, "horizon": horizon, "n_iters": n_iters,
                             "eval_every": eval_every},
                       use_wandb=use_wandb, runs_dir=RUNS_DIR)

    # fresh states on the adversary's first proposals
    key, k_gp, k_sp, k_sa = jax.random.split(key, 4)
    actions, gen_params = sample_actions_batch(adv, k_gp, cfg, n_envs)
    states_p = jax.vmap(build_from_params, in_axes=(0, 0, None))(
        jax.random.split(k_sp, n_envs), gen_params, cfg)
    states_a = jax.vmap(build_from_params, in_axes=(0, 0, None))(
        jax.random.split(k_sa, n_envs), gen_params, cfg)

    print(f"GENESIS PAIRED [{tag}] | {n_iters} iters | warmup {warmup_iters} | warm_start="
          f"{bool(warm_start_ckpt)} | device {jax.devices()[0].platform}")
    print(f"{'iter':>4} | {'protag succ%':>12} | {'regret':>7} | {'adv wall':>8} | {'p_ent':>6} | {'sec':>5}")
    t0 = time.perf_counter()
    hist = []
    for it in range(start_iter + 1, n_iters + 1):
        key, k_gp, k_p, k_a, k_reg = jax.random.split(key, 5)
        actions, gen_params = sample_actions_batch(adv, k_gp, cfg, n_envs)   # this iter's maps

        protag, opt_p, states_p, norm_p, dp = agent_step(protag, opt_p, states_p, gen_params, k_p, norm_p)
        antag, opt_a, states_a, norm_a, da = agent_step(antag, opt_a, states_a, gen_params, k_a, norm_a)

        reg = regret_jit(protag, antag, gen_params, cfg, norm_p, norm_a, k_reg)
        mean_regret = float(reg["regret"].mean())
        if it > warmup_iters:            # warmup: let the agents settle before the adversary learns
            adv, opt_adv, _ = adv_step(adv, opt_adv, actions, reg["regret"])

        if it % eval_every == 0 or it == 1:
            key, k_eval = jax.random.split(key)
            succ = float(evaluate(protag, k_eval, norm_p))
            adv_wall = float(_squash(adv.cont_loc[0], cfg.wall_density_min, cfg.wall_density_max))
            hist.append((it, succ, mean_regret))
            logger.log(it, {"protag_success": succ, "mean_regret": mean_regret,
                            "adv_wall_density": adv_wall, "protag_entropy": dp["entropy"],
                            "antag_reward": da["mean_reward"]})
            print(f"{it:>4} | {succ*100:>11.1f} | {mean_regret:>7.2f} | {adv_wall:>8.3f} | "
                  f"{float(dp['entropy']):>6.3f} | {time.perf_counter()-t0:>5.1f}", flush=True)
            # crash-resilient: overwrite the plain protagonist checkpoint (for visualize/watch) AND
            # the full-state resume snapshot every eval, so an unclean shutdown loses <= eval_every
            # iterations and `python -m genesis.paired` continues exactly where it stopped.
            save_checkpoint(os.path.join(base, "protag_ckpt"), protag, norm_p, hidden=hidden,
                            env_cfg=cfg, ppo_cfg=ppo_cfg, seed=seed, update=it)
            save_paired_state(resume_dir, protag=protag, antag=antag, adv=adv,
                              opts=(opt_p, opt_a, opt_adv), norm_p=norm_p, norm_a=norm_a, it=it,
                              key=key, meta=resume_meta)

    logger.close()
    save_checkpoint(os.path.join(base, "protag_ckpt"), protag, norm_p, hidden=hidden, env_cfg=cfg,
                    ppo_cfg=ppo_cfg, seed=seed, update=n_iters)
    final = f"{hist[-1][1]*100:.1f}%" if hist else "(already complete)"
    print(f"[paired] done | final protag success {final} | saved {base}/protag_ckpt")
    return protag, norm_p, adv, hist


def main():
    """Run PAIRED warm-started from the curriculum agent. Tunables via env vars so you can dial the
    GPU load down without editing code (the full 32x32 two-agent run is heavy — a laptop that reboots
    under sustained load should lower GENESIS_ENVS / GENESIS_ITERS):

        GENESIS_ENVS   parallel envs per agent   (default 128; was 256 — lighter on power/thermals)
        GENESIS_ITERS  PAIRED iterations         (default 300)
        GENESIS_EVERY  eval + checkpoint stride  (default 10 -> a crash loses <=10 iters)
    """
    ckpt = os.path.join(os.path.dirname(os.path.dirname(__file__)), "runs", "curriculum", "rung4_ckpt")
    cfg = EnvConfig(height=32, width=32, max_steps=256, r_goal=50.0, time_penalty=0.01,
                    lambda_budget=0.0, shaping_coef=0.1, wall_density_max=0.15, fog_enabled=True, b0=300.0)
    warm = ckpt if os.path.isdir(ckpt) else None
    n_envs = int(os.environ.get("GENESIS_ENVS", 128))
    n_iters = int(os.environ.get("GENESIS_ITERS", 300))
    every = int(os.environ.get("GENESIS_EVERY", 10))
    train_paired(cfg, warm_start_ckpt=warm, tag="paired", n_envs=n_envs, n_iters=n_iters,
                 eval_every=every, n_eval=128)


if __name__ == "__main__":
    main()
