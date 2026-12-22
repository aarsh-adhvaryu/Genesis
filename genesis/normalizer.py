"""normalizer.py - running mean/std observation normalizer (PureJaxRL-style).

The controller trains on much better-conditioned inputs if each obs feature is standardized to
~zero-mean/unit-variance. We keep running statistics over all observations seen in training and
apply  obs_norm = clip((obs - mean)/sqrt(var + eps), -clip, clip).

Stats are updated once per PPO iteration from that iteration's rollout observations using the
parallel (Chan et al.) variance combine, so the update is exact and order-independent - not an
EMA. The normalizer is a small pytree (NamedTuple), carried alongside the network and serialized
into checkpoints so evaluation uses the same statistics as training.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

_EPS = 1e-8
_CLIP = 10.0


class RunningNorm(NamedTuple):
    mean: Array   # (obs_dim,) running mean
    var: Array    # (obs_dim,) running variance
    count: Array  # () effective sample count (float)


def init_norm(obs_dim: int) -> RunningNorm:
    """Fresh normalizer: zero mean, unit var, tiny count (avoids a divide-by-zero on the first update)."""
    return RunningNorm(jnp.zeros(obs_dim), jnp.ones(obs_dim), jnp.float32(1e-4))


def normalize(norm: RunningNorm, obs: Array) -> Array:
    """Standardize `obs` (single vector or batched on the leading axis) and clip to [-CLIP, CLIP]."""
    return jnp.clip((obs - norm.mean) / jnp.sqrt(norm.var + _EPS), -_CLIP, _CLIP)


def update_norm(norm: RunningNorm, batch: Array) -> RunningNorm:
    """Fold a batch of observations (M, obs_dim) into the running stats (parallel variance combine).

        delta   = batch_mean - mean
        tot     = count + M
        mean'   = mean + delta * M / tot
        M2      = var*count + batch_var*M + delta^2 * count*M / tot
        var'    = M2 / tot
    """
    b_mean = batch.mean(axis=0)
    b_var = batch.var(axis=0)
    b_count = batch.shape[0]

    delta = b_mean - norm.mean
    tot = norm.count + b_count
    new_mean = norm.mean + delta * b_count / tot
    m2 = norm.var * norm.count + b_var * b_count + jnp.square(delta) * norm.count * b_count / tot
    new_var = m2 / tot
    return RunningNorm(new_mean, new_var, tot)
