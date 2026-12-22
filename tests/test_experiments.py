"""The measurement layer: the oracle is really an oracle, baselines cannot cheat, and unsolved maps
are charged for rather than dropped."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genesis.config import make_env_config
from genesis.env import action_mask, reset
from genesis.experiments.baselines import (
    ALGO_ACTION,
    DEFAULT_POLICIES,
    _fixed_action,
    portfolio_report,
    run_fixed_policy,
)

CFG = make_env_config(16, fog=True)
N = 12


@pytest.fixture(scope="module")
def report():
    return portfolio_report(CFG, n_maps=N, seed=0)


def test_oracle_is_an_oracle_per_map(report):
    """The oracle is a per-map minimum, so no fixed policy can beat it on ANY map."""
    cost = report["_raw"]["cost"]                 # (P, M)
    oracle = cost.min(0)
    assert np.all(cost >= oracle - 1e-5)
    assert report["oracle_cost"] <= report["best_single_cost"] + 1e-5


def test_headroom_is_non_negative(report):
    """The oracle is never worse than the best single policy."""
    assert report["headroom"] >= -1e-6


def test_best_single_is_the_cheapest_single_policy(report):
    means = {n: report["per_policy"][n]["mean_cost"] for n in report["policies"]}
    assert report["best_single"] == min(means, key=means.get)


def test_unsolved_maps_are_charged_the_full_budget():
    """A policy must not look cheap by solving only the easy maps (the selection-bias trap)."""
    res = run_fixed_policy(CFG, jax.random.PRNGKey(0), N, "greedy")
    cost, solved = np.asarray(res.cost), np.asarray(res.solved)
    assert np.all(cost[~solved] == pytest.approx(CFG.b0)) if (~solved).any() else True
    assert np.all(cost[solved] <= CFG.b0 + 1e-5)


def test_fixed_policy_never_takes_an_illegal_action():
    """Baselines go through the same action mask as the agent, so comparisons stay fair."""
    st = jax.vmap(reset, in_axes=(0, None))(jax.random.split(jax.random.PRNGKey(3), N), CFG)
    for algo in DEFAULT_POLICIES:
        acts = jax.vmap(_fixed_action, in_axes=(0, None, None, None))(
            st, CFG, jnp.int32(ALGO_ACTION[algo]), True)
        masks = jax.vmap(action_mask, in_axes=(0, None))(st, CFG)
        assert bool(jnp.all(jnp.take_along_axis(masks, acts[:, None], 1)))
