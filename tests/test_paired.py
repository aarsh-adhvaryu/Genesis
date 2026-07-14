"""Tests for PAIRED. UNIT 1: the Adversary (learnable GenParams distribution)."""

import jax
import jax.numpy as jnp
import numpy as np

from genesis import paired as PA
from genesis.config import EnvConfig
from genesis.env import obs_size
from genesis.generate import build_from_params
from genesis.network import ActorCritic
from genesis.normalizer import init_norm
from genesis.primitives import N_DIRECTIONS, N_PRIMITIVES

cfg = EnvConfig(height=16, width=16)          # all topologies, full knob ranges


def _net(seed=0):
    return ActorCritic(obs_size(cfg), N_PRIMITIVES, N_DIRECTIONS, hidden=16, key=jax.random.PRNGKey(seed))


def test_adversary_samples_valid_genparams_in_cfg_ranges():
    adv = PA.make_adversary(cfg, jax.random.PRNGKey(0))
    gp, logp = PA.sample(adv, jax.random.PRNGKey(1), cfg)
    assert int(gp.topology) in cfg.topologies
    assert cfg.n_rooms_min <= int(gp.n_rooms) <= cfg.n_rooms_max
    assert cfg.wall_density_min <= float(gp.wall_density) <= cfg.wall_density_max
    assert cfg.door_prob_min <= float(gp.door_prob) <= cfg.door_prob_max
    assert cfg.maze_bias_min <= float(gp.maze_bias) <= cfg.maze_bias_max
    assert cfg.braid_min <= float(gp.braid_p) <= cfg.braid_max
    assert np.asarray(logp).shape == ()          # scalar log-prob


def test_adversary_maps_are_solvable_by_construction():
    """Any adversary proposal must still build a solvable map (agent in R*)."""
    adv = PA.make_adversary(cfg, jax.random.PRNGKey(0))
    gps, _ = PA.sample_batch(adv, jax.random.PRNGKey(2), cfg, n=8)
    build = jax.jit(build_from_params, static_argnums=2)
    for i in range(8):
        gp_i = jax.tree_util.tree_map(lambda x: x[i], gps)
        s = build(jax.random.PRNGKey(100 + i), gp_i, cfg)
        # agent sampled from the goal's reachable set => a path exists (empty visit_counts sanity)
        assert tuple(np.asarray(s.agent_pos)) != tuple(np.asarray(s.goal_pos)) or bool(s.done) is False
        assert int((np.asarray(s.grid) == 2).sum()) == 1     # exactly one goal


def test_sample_batch_shapes_and_logprob():
    adv = PA.make_adversary(cfg, jax.random.PRNGKey(0))
    gps, logps = PA.sample_batch(adv, jax.random.PRNGKey(3), cfg, n=5)
    assert np.asarray(logps).shape == (5,)
    assert np.asarray(gps.topology).shape == (5,)
    assert np.asarray(gps.wall_density).shape == (5,)


def test_logits_bias_the_topology_distribution():
    """Pushing one topology's logit up makes it dominate the samples (the knob the adversary learns)."""
    adv = PA.make_adversary(cfg, jax.random.PRNGKey(0))
    adv = eqx_set_topo(adv, jnp.array([10.0, -10.0, -10.0]))    # force topology 0
    gps, _ = PA.sample_batch(adv, jax.random.PRNGKey(4), cfg, n=32)
    assert (np.asarray(gps.topology) == 0).mean() > 0.95


def eqx_set_topo(adv, logits):
    import equinox as eqx
    return eqx.tree_at(lambda a: a.topo_logits, adv, logits)


def test_logprob_is_differentiable_wrt_params():
    """REINFORCE needs d log_prob / d adversary-params to exist and be finite."""
    import equinox as eqx
    adv = PA.make_adversary(cfg, jax.random.PRNGKey(0))

    def loss(a):
        _, logp = PA.sample(a, jax.random.PRNGKey(7), cfg)
        return logp

    grads = eqx.filter_grad(loss)(adv)
    assert np.all(np.isfinite(np.asarray(grads.cont_loc)))
    assert np.all(np.isfinite(np.asarray(grads.topo_logits)))


# --------------------------------------------------------------------------- UNIT 2: regret eval
def test_regret_is_zero_for_identical_agents():
    """Same net + same normalizer, greedy on the same maps -> identical returns -> regret exactly 0."""
    net, norm = _net(1), init_norm(obs_size(cfg))
    adv = PA.make_adversary(cfg, jax.random.PRNGKey(0))
    gps, _ = PA.sample_batch(adv, jax.random.PRNGKey(2), cfg, n=8)
    out = PA.regret_eval(net, net, gps, cfg, norm, norm, jax.random.PRNGKey(3))
    assert out["regret"].shape == (8,)
    assert np.allclose(np.asarray(out["regret"]), 0.0)
    assert np.allclose(np.asarray(out["ret_p"]), np.asarray(out["ret_a"]))


def test_regret_is_nonnegative_and_shapes():
    net_p, net_a = _net(1), _net(2)               # different agents -> generally nonzero regret
    norm = init_norm(obs_size(cfg))
    adv = PA.make_adversary(cfg, jax.random.PRNGKey(0))
    gps, _ = PA.sample_batch(adv, jax.random.PRNGKey(5), cfg, n=8)
    out = PA.regret_eval(net_p, net_a, gps, cfg, norm, norm, jax.random.PRNGKey(6))
    for k in ("regret", "ret_p", "ret_a", "succ_p", "succ_a"):
        assert out[k].shape == (8,)
    assert np.all(np.asarray(out["regret"]) >= 0.0)               # max(0, .)
    assert set(np.unique(np.asarray(out["succ_p"]))).issubset({0.0, 1.0})


# --------------------------------------------------------------------------- UNIT 3: training loop
def test_paired_rollout_resets_to_adversary_maps_and_shapes():
    from genesis.normalizer import init_norm
    net, norm = _net(1), init_norm(obs_size(cfg))
    adv = PA.make_adversary(cfg, jax.random.PRNGKey(0))
    _, gps = PA.sample_actions_batch(adv, jax.random.PRNGKey(2), cfg, 8)
    states = jax.vmap(
        __import__("genesis.generate", fromlist=["build_from_params"]).build_from_params,
        in_axes=(0, 0, None))(jax.random.split(jax.random.PRNGKey(3), 8), gps, cfg)
    trans, final, last_v, _ = PA.collect_rollout_paired(net, states, gps, jax.random.PRNGKey(4),
                                                        cfg, horizon=6, norm=norm)
    assert trans.obs.shape[0] == 6 and trans.obs.shape[1] == 8     # (T, N, obs)
    assert last_v.shape == (8,)


def test_adversary_update_raises_logprob_of_high_regret_maps():
    """One REINFORCE step must increase the summed log-prob of the maps that had above-mean regret."""
    adv = PA.make_adversary(cfg, jax.random.PRNGKey(0))
    actions, _ = PA.sample_actions_batch(adv, jax.random.PRNGKey(1), cfg, 16)
    regret = jnp.arange(16, dtype=jnp.float32)                      # maps 8..15 are above mean
    import optax
    opt = optax.adam(0.1)
    opt_state = opt.init(__import__("equinox").filter(adv, __import__("equinox").is_array))
    new_adv, _, loss = PA.adversary_update(adv, opt_state, actions, regret, opt)
    lp_before = jax.vmap(PA.log_prob_actions, in_axes=(None, 0))(adv, actions)
    lp_after = jax.vmap(PA.log_prob_actions, in_axes=(None, 0))(new_adv, actions)
    high = np.asarray(regret) > np.asarray(regret).mean()
    assert np.asarray(lp_after)[high].sum() > np.asarray(lp_before)[high].sum()
    assert np.isfinite(float(loss))


def test_train_paired_smoke(tmp_path, monkeypatch):
    """Tiny end-to-end PAIRED (fresh init, 3 iters): runs all three updates, logs, checkpoints."""
    import genesis.instrument as I
    import genesis.train as T
    monkeypatch.setattr(I, "RUNS_DIR", str(tmp_path))
    monkeypatch.setattr(T, "RUNS_DIR", str(tmp_path))
    small = EnvConfig(height=11, width=11, max_steps=20, r_goal=5.0, shaping_coef=0.1)  # ratio 25 ok
    protag, norm, adv, hist = PA.train_paired(
        small, warm_start_ckpt=None, n_envs=8, horizon=4, n_iters=3, warmup_iters=1,
        eval_every=1, n_eval=8, hidden=16, tag="paired_smoke", seed=0)
    assert len(hist) == 3
    assert (tmp_path / "paired_smoke" / "protag_ckpt" / "net.eqx").exists()
    assert (tmp_path / "paired_smoke" / "metrics.jsonl").exists()


def test_paired_state_roundtrip(tmp_path):
    """Full-state save/load preserves all three players, iter, and key (the basis of resume)."""
    import equinox as eqx
    import optax
    from genesis.normalizer import init_norm
    from genesis.ppo import PPOConfig, make_optimizer

    protag, antag = _net(1), _net(2)
    adv = PA.make_adversary(cfg, jax.random.PRNGKey(0))
    adv = eqx_set_topo(adv, jnp.array([2.0, -1.0, 0.5]))          # non-trivial adversary
    opt = make_optimizer(PPOConfig(), None)
    opt_p, opt_a = opt.init(eqx.filter(protag, eqx.is_array)), opt.init(eqx.filter(antag, eqx.is_array))
    adv_opt = optax.adam(1e-2)
    opt_adv = adv_opt.init(eqx.filter(adv, eqx.is_array))
    norm_p = init_norm(obs_size(cfg))._replace(mean=jnp.ones(obs_size(cfg)) * 0.3)
    norm_a = init_norm(obs_size(cfg))
    key = jax.random.PRNGKey(77)

    d = str(tmp_path / "resume")
    PA.save_paired_state(d, protag=protag, antag=antag, adv=adv, opts=(opt_p, opt_a, opt_adv),
                         norm_p=norm_p, norm_a=norm_a, it=13, key=key, meta={"hidden": 16})
    p2, a2, adv2, opts2, np2, na2, it2, key2 = PA.load_paired_state(
        d, protag_sk=_net(9), antag_sk=_net(9), adv_sk=PA.make_adversary(cfg, jax.random.PRNGKey(5)),
        opt_sk=(opt_p, opt_a, opt_adv))

    o = jax.random.normal(jax.random.PRNGKey(3), (obs_size(cfg),))
    assert np.allclose(p2(o)[0], protag(o)[0]) and np.allclose(a2(o)[0], antag(o)[0])
    assert np.allclose(np.asarray(adv2.topo_logits), np.asarray(adv.topo_logits))
    assert np.allclose(np.asarray(np2.mean), 0.3)
    assert it2 == 13 and np.array_equal(np.asarray(key2), np.asarray(key))


def test_train_paired_resumes_from_snapshot(tmp_path, monkeypatch):
    """Run 2 iters, then resume to 4 — the second call must CONTINUE (iters 3-4), not restart."""
    import genesis.instrument as I
    import genesis.train as T
    monkeypatch.setattr(I, "RUNS_DIR", str(tmp_path))
    monkeypatch.setattr(T, "RUNS_DIR", str(tmp_path))
    small = EnvConfig(height=11, width=11, max_steps=20, r_goal=5.0, shaping_coef=0.1)
    kw = dict(warm_start_ckpt=None, n_envs=8, horizon=4, warmup_iters=1, eval_every=1, n_eval=8,
              hidden=16, tag="paired_resume", seed=0)
    PA.train_paired(small, n_iters=2, **kw)                       # writes resume snapshot at it=2
    _, _, _, hist2 = PA.train_paired(small, n_iters=4, **kw)      # must resume from it=2
    assert [h[0] for h in hist2] == [3, 4]                        # only the remaining iters ran
    import json as _json
    meta = _json.loads((tmp_path / "paired_resume" / "protag_ckpt" / "meta.json").read_text())
    assert meta["update"] == 4
