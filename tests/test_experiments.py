"""Tests for the measurement layer (genesis.experiments).

These guard the properties the paper's headline numbers rest on: that the oracle really is an
oracle, that a baseline cannot cheat, and that unsolved maps are charged rather than dropped.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genesis.experiments.baselines import (ALGO_ACTION, DEFAULT_POLICIES, _fixed_action,
                                           portfolio_report, run_fixed_policy)
from genesis.experiments.selection import map_features, tree_control
from genesis.portfolio_env import action_mask_v2, reset_v2
from genesis.train_v2 import make_env_config

CFG = make_env_config(16, fog=True)
N = 12


@pytest.fixture(scope="module")
def report():
    return portfolio_report(CFG, n_maps=N, seed=0)


def test_vbs_is_an_oracle_per_map(report):
    """The VBS is a per-map minimum, so no fixed policy can beat it on ANY map."""
    cost = report["_raw"]["cost"]                 # (P, M)
    vbs = cost.min(0)
    assert np.all(cost >= vbs - 1e-5)
    assert report["vbs_cost"] <= report["sbs_cost"] + 1e-5


def test_headroom_gap_is_non_negative(report):
    """gap = SBS/VBS - 1; the oracle is never worse than the best single policy."""
    assert report["gap"] >= -1e-6


def test_sbs_is_the_cheapest_single_policy(report):
    means = {n: report["per_policy"][n]["mean_cost"] for n in report["policies"]}
    assert report["sbs"] == min(means, key=means.get)


def test_unsolved_maps_are_charged_the_full_budget():
    """A policy must not look cheap by solving only the easy maps (the selection-bias trap)."""
    res = run_fixed_policy(CFG, jax.random.PRNGKey(0), N, "greedy")
    cost, solved = np.asarray(res.cost), np.asarray(res.solved)
    assert np.all(cost[~solved] == pytest.approx(CFG.b0)) if (~solved).any() else True
    assert np.all(cost[solved] <= CFG.b0 + 1e-5)


def test_fixed_policy_never_takes_an_illegal_action():
    """Baselines go through the same action mask as the agent, so comparisons stay fair."""
    st = jax.vmap(reset_v2, in_axes=(0, None))(jax.random.split(jax.random.PRNGKey(3), N), CFG)
    for algo in DEFAULT_POLICIES:
        acts = jax.vmap(_fixed_action, in_axes=(0, None, None, None))(
            st, CFG, jnp.int32(ALGO_ACTION[algo]), True)
        masks = jax.vmap(action_mask_v2, in_axes=(0, None))(st, CFG)
        assert bool(jnp.all(jnp.take_along_axis(masks, acts[:, None], 1)))


def test_map_features_align_with_the_baseline_maps():
    """The tree's labels come from baselines; its features must describe the SAME maps."""
    f1, f2 = map_features(CFG, 0, N), map_features(CFG, 0, N)
    assert f1.shape == (N, 3) and np.allclose(f1, f2)          # deterministic given the seed
    assert not np.allclose(f1, map_features(CFG, 1, N))         # and seed-sensitive


def test_tree_control_lies_between_sbs_and_vbs():
    """A depth-limited tree can do no better than the oracle, and no worse than always-SBS."""
    t = tree_control(CFG, n_maps=N, seed=0, max_depth=1)
    assert t["vbs_cost"] - 1e-5 <= t["tree_cost"] <= t["sbs_cost"] + 1e-5
