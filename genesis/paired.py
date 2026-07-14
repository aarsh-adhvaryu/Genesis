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

import distrax
import equinox as eqx
import jax
import jax.numpy as jnp

from genesis.config import EnvConfig
from genesis.generate import GenParams, build_from_params
from genesis.primitives import step_primitive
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


def sample(adv: Adversary, key: jax.Array, cfg: EnvConfig):
    """Sample one GenParams from the adversary. Returns (GenParams, log_prob scalar).

    log_prob is the score-function log-density of the sampled (topology, n_rooms, latent z) — the
    quantity REINFORCE weights by regret. vmap over a batch of keys to propose many maps at once.
    """
    k_t, k_n, k_c = jax.random.split(key, 3)

    topo_dist = distrax.Categorical(logits=adv.topo_logits)
    ti = topo_dist.sample(seed=k_t)
    topology = jnp.asarray(cfg.topologies, dtype=jnp.int32)[ti]

    nroom_dist = distrax.Categorical(logits=adv.nroom_logits)
    ni = nroom_dist.sample(seed=k_n)
    n_rooms = (cfg.n_rooms_min + ni).astype(jnp.int32)

    scale = jnp.exp(adv.cont_log_scale)
    cont_dist = distrax.Normal(adv.cont_loc, scale)
    z = cont_dist.sample(seed=k_c)                       # (4,) latent
    knobs = {name: _squash(z[i], getattr(cfg, lo), getattr(cfg, hi))
             for i, (name, (lo, hi)) in enumerate(zip(_CONT_KNOBS, _CONT_RANGES))}

    gp = GenParams(topology=topology, n_rooms=n_rooms,
                   wall_density=knobs["wall_density"], door_prob=knobs["door_prob"],
                   maze_bias=knobs["maze_bias"], braid_p=knobs["braid_p"])
    log_prob = topo_dist.log_prob(ti) + nroom_dist.log_prob(ni) + cont_dist.log_prob(z).sum()
    return gp, log_prob


def sample_batch(adv: Adversary, key: jax.Array, cfg: EnvConfig, n: int):
    """Propose `n` maps at once. Returns (GenParams batched on leading axis n, log_prob (n,))."""
    keys = jax.random.split(key, n)
    return jax.vmap(sample, in_axes=(None, 0, None))(adv, keys, cfg)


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
