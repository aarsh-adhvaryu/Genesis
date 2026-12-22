"""ppo.py - PPO: advantage estimation (GAE) and the clipped policy update (Optax + Equinox).

Loss (per minibatch; advantages normalized):
    ratio   = exp(logp_new - logp_old)
    L_clip  = mean( min( ratio*A , clip(ratio, 1-eps, 1+eps)*A ) )      # policy gain (maximize)
    L_value = mean( (V_new - return)^2 )
    total   = -L_clip + vf_coef*0.5*L_value - ent_coef*entropy

GAE turns a rollout into advantages, i.e. "how much better than expected was this action?". Going
backwards in time:
    delta_t  = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
    A_t      = delta_t + gamma * lam * (1 - done_t) * A_{t+1}
    return_t = A_t + V(s_t)

make_update returns a function that runs n_epochs over n_minibatches of shuffled data, applying an
Optax step (global-norm clip -> Adam) each minibatch. Equinox convention: params = the array leaves
of the module; grads come from eqx.filter_value_and_grad.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import distrax
import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jax import lax

from genesis.normalizer import RunningNorm, normalize

ILLEGAL = -1e9   # logit given to an action the robot cannot take


@dataclass(frozen=True)
class PPOConfig:
    lr: float = 2.5e-4
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    n_epochs: int = 4
    n_minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95


class Transition(NamedTuple):
    """One step of every parallel world. After a rollout the leading axes are (T, N)."""

    obs: jax.Array
    action: jax.Array
    log_prob: jax.Array   # log pi(action | obs) when it was chosen
    value: jax.Array      # V(s) when it was chosen
    reward: jax.Array
    done: jax.Array
    mask: jax.Array       # which actions were legal


class Batch(NamedTuple):
    """Flattened rollout data (leading axis T * N), the input to the PPO update."""

    obs: jax.Array
    action: jax.Array
    log_prob: jax.Array
    value: jax.Array
    advantage: jax.Array
    ret: jax.Array        # the target for the critic
    mask: jax.Array


class Metrics(NamedTuple):
    loss: jax.Array
    pg_loss: jax.Array
    v_loss: jax.Array
    entropy: jax.Array
    approx_kl: jax.Array
    clip_frac: jax.Array


def compute_gae(transitions: Transition, last_value: jax.Array, gamma: float, lam: float):
    """(T, N) rollout + value of the state after it -> (advantages, returns), both (T, N)."""

    def body(carry, x):
        gae, next_value = carry
        value, reward, done = x
        not_done = 1.0 - done.astype(jnp.float32)
        delta = reward + gamma * next_value * not_done - value
        gae = delta + gamma * lam * not_done * gae
        return (gae, value), gae

    init = (jnp.zeros_like(last_value), last_value)
    xs = (transitions.value, transitions.reward, transitions.done)
    _, advantages = lax.scan(body, init, xs, reverse=True)
    return advantages, advantages + transitions.value


def make_optimizer(ppo: PPOConfig, n_opt_steps: int | None = None) -> optax.GradientTransformation:
    """Global-norm gradient clipping followed by Adam. If `n_opt_steps` is given, the learning rate
    is LINEARLY ANNEALED lr -> 0 over that many optimizer steps (n_updates*n_epochs*n_minibatches),
    the standard PPO schedule; otherwise the lr is constant."""
    lr = ppo.lr if n_opt_steps is None else optax.linear_schedule(ppo.lr, 0.0, n_opt_steps)
    return optax.chain(optax.clip_by_global_norm(ppo.max_grad_norm), optax.adam(lr))


def ppo_loss(net, batch: Batch, ppo: PPOConfig, norm: RunningNorm):
    logits, value = jax.vmap(net)(normalize(norm, batch.obs))
    # re-apply the SAME legal-action mask used at action time so the ratio is consistent
    dist = distrax.Categorical(logits=jnp.where(batch.mask, logits, ILLEGAL))
    log_prob = dist.log_prob(batch.action)

    # normalize advantages within the minibatch (stabilizes the policy gradient scale)
    adv = batch.advantage
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    ratio = jnp.exp(log_prob - batch.log_prob)
    pg_unclipped = ratio * adv
    pg_clipped = jnp.clip(ratio, 1.0 - ppo.clip_eps, 1.0 + ppo.clip_eps) * adv
    pg_loss = -jnp.minimum(pg_unclipped, pg_clipped).mean()          # maximize gain -> minimize -gain

    # clipped value loss (PPO2): penalize the larger of raw / clipped-around-V_old squared error,
    # so a single update can't move V too far - the value analogue of the policy trust region.
    v_clipped = batch.value + jnp.clip(value - batch.value, -ppo.clip_eps, ppo.clip_eps)
    v_loss = 0.5 * jnp.mean(jnp.maximum((value - batch.ret) ** 2, (v_clipped - batch.ret) ** 2))
    entropy = dist.entropy().mean()
    total = pg_loss + ppo.vf_coef * v_loss - ppo.ent_coef * entropy

    # diagnostics (not differentiated): how far the policy moved, how often clipping bound
    approx_kl = jnp.mean(batch.log_prob - log_prob)
    clip_frac = jnp.mean((jnp.abs(ratio - 1.0) > ppo.clip_eps).astype(jnp.float32))
    return total, Metrics(total, pg_loss, v_loss, entropy, approx_kl, clip_frac)


def make_update(optimizer: optax.GradientTransformation, ppo: PPOConfig):
    """Return update(net, opt_state, batch, key, norm) -> (net, opt_state, mean_metrics)."""

    def loss_fn(net, b, norm):
        return ppo_loss(net, b, ppo, norm)

    def update(net, opt_state, batch: Batch, key, norm: RunningNorm):
        n_samples = batch.obs.shape[0]
        mb_size = n_samples // ppo.n_minibatches

        def epoch(carry, epoch_key):
            net, opt_state = carry
            perm = jax.random.permutation(epoch_key, n_samples)
            shuffled = jax.tree_util.tree_map(lambda x: x[perm], batch)
            minibatches = jax.tree_util.tree_map(
                lambda x: x.reshape((ppo.n_minibatches, mb_size) + x.shape[1:]), shuffled
            )

            def mb_step(carry, mb):
                net, opt_state = carry
                (_, metrics), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(net, mb, norm)
                updates, opt_state = optimizer.update(grads, opt_state)
                net = eqx.apply_updates(net, updates)
                return (net, opt_state), metrics

            (net, opt_state), metrics = lax.scan(mb_step, (net, opt_state), minibatches)
            return (net, opt_state), metrics

        (net, opt_state), metrics = lax.scan(
            epoch, (net, opt_state), jax.random.split(key, ppo.n_epochs)
        )
        mean_metrics = jax.tree_util.tree_map(jnp.mean, metrics)  # over (n_epochs, n_minibatches)
        return net, opt_state, mean_metrics

    return update
