"""Tests for the threshold-gated difficulty curriculum machinery (not a learning test).

Two tiny end-to-end runs redirected to tmp_path: one where the threshold is trivially met (every
rung graduates immediately) and one where it's unreachable (every rung hits the update cap).
"""

import json

import jax
import numpy as np

from genesis import curriculum as C
from genesis import instrument as I
from genesis import train as T
from genesis.config import EnvConfig
from genesis.env import obs_size


def test_default_ladder_shape_is_constant_and_hardens():
    levels = C.default_ladder()
    assert len(levels) == 5
    dims = {obs_size(c) for c in levels}
    assert len(dims) == 1, "obs is grid-independent, so all rungs share it (network built once)"
    # difficulty grows: grid size non-decreasing, fog only at the very end, budget grows with grid
    assert [c.height for c in levels] == sorted(c.height for c in levels)
    assert levels[0].height == 11 and levels[-1].height == 32
    assert [c.fog_enabled for c in levels] == [False, False, False, False, True]
    assert [c.b0 for c in levels] == sorted(c.b0 for c in levels)          # generosity grows with grid
    assert all(c.lambda_budget == 0.0 for c in levels)                     # no idling incentive
    assert levels[-1].wall_density_max > 0.0


def _tiny_two_rungs():
    return C.default_ladder()[:2]


def test_curriculum_graduates_every_rung_when_threshold_trivial(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RUNS_DIR", str(tmp_path))
    monkeypatch.setattr(I, "RUNS_DIR", str(tmp_path))
    monkeypatch.setattr(T, "RUNS_DIR", str(tmp_path))
    net, norm, hist = C.train_curriculum(
        _tiny_two_rungs(), threshold=0.0,            # succ >= 0 always -> graduate at first eval
        n_envs=16, horizon=8, max_updates_per_rung=5, eval_every=1, n_eval=16, hidden=16,
        tag="curr_master", seed=0)
    summary = json.loads((tmp_path / "curr_master" / "summary.json").read_text())
    assert summary["all_mastered"] is True
    assert [r["updates"] for r in summary["rungs"]] == [1, 1]   # graduated on the first eval each
    assert (tmp_path / "curr_master" / "curriculum_curve.png").exists()
    for r in (0, 1):
        assert (tmp_path / "curr_master" / f"rung{r}_ckpt" / "net.eqx").exists()


def test_curriculum_caps_when_threshold_unreachable(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RUNS_DIR", str(tmp_path))
    monkeypatch.setattr(I, "RUNS_DIR", str(tmp_path))
    monkeypatch.setattr(T, "RUNS_DIR", str(tmp_path))
    _, _, hist = C.train_curriculum(
        _tiny_two_rungs(), threshold=2.0,            # unreachable -> hit the cap on every rung
        n_envs=16, horizon=8, max_updates_per_rung=2, eval_every=1, n_eval=16, hidden=16,
        tag="curr_cap", seed=0)
    summary = json.loads((tmp_path / "curr_cap" / "summary.json").read_text())
    assert summary["all_mastered"] is False
    assert all(r["updates"] == 2 for r in summary["rungs"])      # ran to the cap each rung
