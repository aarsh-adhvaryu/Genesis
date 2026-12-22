"""network.py - the controller: a small actor-critic MLP (Equinox).

One shared trunk, two heads:
  policy_head : observation -> one score (logit) per action
  critic_head : observation -> V(s), a guess at the total future reward from here

It takes a SINGLE observation; use jax.vmap for a batch.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp


class ActorCritic(eqx.Module):
    trunk: list
    policy_head: eqx.nn.Linear
    critic_head: eqx.nn.Linear

    def __init__(self, obs_dim: int, n_actions: int, hidden: int, *, key):
        # Five keys although only four are used: the fourth belonged to a head that was removed, and
        # keeping the split means a given seed still produces the same network as before.
        k1, k2, k3, _, k5 = jax.random.split(key, 5)
        self.trunk = [
            eqx.nn.Linear(obs_dim, hidden, key=k1),
            eqx.nn.Linear(hidden, hidden, key=k2),
        ]
        self.policy_head = eqx.nn.Linear(hidden, n_actions, key=k3)
        self.critic_head = eqx.nn.Linear(hidden, 1, key=k5)

    def __call__(self, obs: jax.Array):
        """(obs_dim,) -> (action logits (n_actions,), value ())."""
        x = obs
        for layer in self.trunk:
            x = jnp.tanh(layer(x))
        return self.policy_head(x), self.critic_head(x)[0]
