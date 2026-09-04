"""selection.py — what the trained controller actually does, and whether a decision tree does it too.

Two questions, both of which a reviewer will ask before anything else.

1. `analyze_agent` -- DESCRIBE the policy. Per-episode action shares split by solved/failed, how
   often it re-plans, and the correlations that decide whether behaviour is context-dependent:
       corr(map roughness, Plan-A* share)   -- does it think harder where careful routing pays?
       corr(map clutter,  Sense share)      -- does it buy information only where information helps?
   The 2026-08-18 audit measured +0.109 for the first (pre-registered threshold was 0.3, so: no)
   and +0.281 for the second (yes -- adaptive sensing, and it only exists under fog).

2. `tree_control` -- the FALSIFICATION. Fit a depth<=2 decision tree on cheap map features
   (roughness, clutter, start-goal distance) predicting which fixed policy the VBS oracle would
   pick, then score the cost of DEPLOYING the tree's choice. If a two-question tree captures most
   of the VBS-SBS headroom, then per-instance algorithm selection here is trivial, RL contributes
   nothing, and the honest paper says so. This is the standard baseline the algorithm-selection
   literature has used since SATzilla; the project's own proposal pre-registered it and it was
   never run.

Deliberately no sklearn: a depth-2 tree over 3 features is a small exhaustive search, and the
scoring metric we want is not accuracy but DEPLOYED COST, which is not what a stock fitter optimizes.

    python -m genesis.experiments.selection --ckpt runs/v2_128/ckpt
    python -m genesis.experiments.selection --tree-only
"""

from __future__ import annotations

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from genesis.experiments.baselines import portfolio_report
from genesis.normalizer import normalize
from genesis.portfolio_env import N_PRIM_V2, action_mask_v2, obs_v2, reset_v2, step_v2

ACTION_NAMES = ["Idle", "Plan-A*", "Plan-Dijkstra", "Plan-Greedy", "Follow", "Sense"]
PLAN_ACTIONS = (1, 2, 3)
FEATURE_NAMES = ("roughness", "clutter", "goal_dist")
_NEG_INF = -1e9


# ------------------------------------------------------------------ map features (shared by both)
def map_features(cfg, seed: int, n_maps: int):
    """(M,3) cheap features any real selector could compute before committing to an algorithm.

    Same PRNGKey construction as baselines.run_fixed_policy, so row i here is the SAME map as
    column i there -- which is what makes the tree's labels valid.
    """
    st = jax.jit(jax.vmap(reset_v2, in_axes=(0, None)), static_argnums=1)(
        jax.random.split(jax.random.PRNGKey(seed), n_maps), cfg)
    rough = np.asarray(jax.vmap(lambda s: (s.terrain > 1.0).mean())(st))
    clutter = np.asarray(jax.vmap(lambda s: (s.grid == 1).mean())(st))
    dist = np.asarray(jax.vmap(lambda s: jnp.abs(s.agent_pos - s.goal_pos).sum())(st)).astype(float)
    return np.stack([rough, clutter, dist / (cfg.height + cfg.width)], 1)


# ------------------------------------------------------------------------------ 1. agent analysis
def analyze_agent(net, norm, cfg, *, n_episodes: int = 256, seed: int = 7) -> dict:
    """Roll greedy (deployed) episodes and summarise the policy."""
    def greedy(s):
        lg, _, _ = net(normalize(norm, obs_v2(s, cfg)))
        return jnp.argmax(jnp.where(action_mask_v2(s, cfg), lg, _NEG_INF)).astype(jnp.int32)

    @jax.jit
    def run(key):
        st = jax.vmap(reset_v2, in_axes=(0, None))(jax.random.split(key, n_episodes), cfg)
        rough = jax.vmap(lambda s: (s.terrain > 1.0).mean())(st)
        clutter = jax.vmap(lambda s: (s.grid == 1).mean())(st)

        def body(carry, _):
            st, done, succ = carry
            a = jax.vmap(greedy)(st)
            nxt, rew, d = jax.vmap(step_v2, in_axes=(0, 0, None))(st, a, cfg)
            newly = d & (~done)
            return (nxt, done | d, succ | (newly & (rew > 0.0))), (a, done)

        (_, _, succ), (acts, was_done) = lax.scan(
            body, (st, jnp.zeros(n_episodes, bool), jnp.zeros(n_episodes, bool)),
            None, length=cfg.max_steps)
        return rough, clutter, succ, acts, was_done

    rough, clutter, succ, acts, was_done = map(np.asarray, run(jax.random.PRNGKey(seed)))
    live = ~was_done                                     # steps that really ran (envs freeze on done)
    counts = np.stack([((acts == i) & live).sum(0) for i in range(N_PRIM_V2)], 1).astype(float)
    tot = np.maximum(counts.sum(1), 1)
    plans = counts[:, list(PLAN_ACTIONS)].sum(1)

    def corr(x, y):
        return float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else float("nan")

    return {
        "success": float(succ.mean()), "n_episodes": n_episodes,
        "mean_steps": float(live.sum(0).mean()),
        "share": {ACTION_NAMES[i]: float(counts[:, i].sum() / counts.sum()) for i in range(N_PRIM_V2)},
        "share_solved": {ACTION_NAMES[i]: float(counts[succ][:, i].sum() / max(counts[succ].sum(), 1))
                         for i in range(N_PRIM_V2)} if succ.any() else {},
        "share_failed": {ACTION_NAMES[i]: float(counts[~succ][:, i].sum() / max(counts[~succ].sum(), 1))
                         for i in range(N_PRIM_V2)} if (~succ).any() else {},
        "plans_per_episode": float(plans.mean()), "replan_frac": float((plans > 1).mean()),
        "corr_roughness_astar": corr(rough, counts[:, 1] / tot),
        "corr_clutter_sense": corr(clutter, counts[:, 5] / tot),
        "corr_roughness_success": corr(rough, succ.astype(float)),
    }


def format_agent(a: dict) -> str:
    L = [f"success {a['success']*100:.1f}%  ({a['n_episodes']} greedy episodes, "
         f"mean {a['mean_steps']:.0f} steps/ep)",
         f"re-planning: {a['plans_per_episode']:.1f} plans/episode, "
         f"{a['replan_frac']*100:.1f}% of episodes re-plan", "",
         f"{'action':<15}{'overall':>9}{'solved':>9}{'failed':>9}"]
    for n in ACTION_NAMES:
        L.append(f"{n:<15}{a['share'][n]*100:>8.1f}%{a['share_solved'].get(n, 0)*100:>8.1f}%"
                 f"{a['share_failed'].get(n, 0)*100:>8.1f}%")
    L += ["", "context-dependence (the whole question):",
          f"  corr(roughness, Plan-A* share) = {a['corr_roughness_astar']:+.3f}   "
          f"[pre-registered threshold 0.300 -> "
          f"{'PASS' if abs(a['corr_roughness_astar']) >= 0.3 else 'FAIL'}]",
          f"  corr(clutter,   Sense  share) = {a['corr_clutter_sense']:+.3f}   "
          f"[adaptive information purchase]"]
    return "\n".join(L)


# ------------------------------------------------------------------ 2. decision-tree falsification
def _leaf(cost):
    """Best single policy for a set of maps: (total cost, policy index)."""
    tot = cost.sum(1)
    i = int(tot.argmin())
    return float(tot[i]), i


def _fit(feats, cost, depth, thresholds):
    """Exhaustive depth-limited tree minimising TOTAL DEPLOYED COST (not classification accuracy)."""
    best_cost, best_pol = _leaf(cost)
    best = (best_cost, ("leaf", best_pol))
    if depth == 0 or cost.shape[1] < 4:
        return best
    for f in range(feats.shape[1]):
        for t in thresholds[f]:
            m = feats[:, f] <= t
            if m.sum() < 2 or (~m).sum() < 2:
                continue
            lo = _fit(feats[m], cost[:, m], depth - 1, thresholds)
            hi = _fit(feats[~m], cost[:, ~m], depth - 1, thresholds)
            if lo[0] + hi[0] < best[0]:
                best = (lo[0] + hi[0], ("split", f, float(t), lo[1], hi[1]))
    return best


def _render(node, policies, indent="  "):
    if node[0] == "leaf":
        return f"{indent}-> always {policies[node[1]]}"
    _, f, t, lo, hi = node
    return (f"{indent}if {FEATURE_NAMES[f]} <= {t:.3f}:\n{_render(lo, policies, indent + '  ')}\n"
            f"{indent}else:\n{_render(hi, policies, indent + '  ')}")


def tree_control(cfg, *, n_maps: int = 192, seed: int = 0, max_depth: int = 2) -> dict:
    """Can a depth<=`max_depth` tree on map features capture the VBS-SBS headroom?"""
    rep = portfolio_report(cfg, n_maps=n_maps, seed=seed)
    cost = rep["_raw"]["cost"]                                   # (P, M) penalized costs
    feats = map_features(cfg, seed, n_maps)
    thresholds = [np.quantile(feats[:, f], np.linspace(0.1, 0.9, 9)) for f in range(feats.shape[1])]
    total, tree = _fit(feats, cost, max_depth, thresholds)
    tree_cost = total / n_maps
    sbs, vbs = rep["sbs_cost"], rep["vbs_cost"]
    # what fraction of the oracle's advantage over the single best algorithm does the tree recover?
    captured = (sbs - tree_cost) / (sbs - vbs) if sbs > vbs else float("nan")
    return {"report": rep, "tree": tree, "tree_cost": tree_cost, "sbs_cost": sbs, "vbs_cost": vbs,
            "gap": rep["gap"], "headroom_captured": float(captured), "max_depth": max_depth}


def format_tree(t: dict) -> str:
    L = [f"SBS (best single algorithm) {t['sbs_cost']:8.1f}",
         f"depth<={t['max_depth']} decision tree      {t['tree_cost']:8.1f}",
         f"VBS (per-map oracle)        {t['vbs_cost']:8.1f}",
         f"\ntotal headroom (VBS vs SBS): {t['gap']*100:+.1f}%",
         f"captured by the tree alone : {t['headroom_captured']*100:.1f}%", "",
         "the tree:", _render(t["tree"], t["report"]["policies"])]
    if t["headroom_captured"] > 0.7:
        L.append("\n>>> A two-question tree captures most of the headroom. Per-instance selection\n"
                 ">>> here is trivial and an RL controller cannot claim credit for learning it.")
    return "\n".join(L)


def main():
    from genesis.train_v2 import load_v2_checkpoint, make_env_config
    ckpt = None
    if "--ckpt" in sys.argv:
        ckpt = sys.argv[sys.argv.index("--ckpt") + 1]
    n_maps = int(os.environ.get("GENESIS_MAPS", 192))

    if ckpt:
        net, norm, meta, cfg = load_v2_checkpoint(ckpt)
        print(f"=== AGENT: {ckpt} (update {meta['update']}, {cfg.height}x{cfg.width}, "
              f"fog={cfg.fog_enabled}) ===\n")
        print(format_agent(analyze_agent(net, norm, cfg)))
    else:
        cfg = make_env_config(int(os.environ.get("GENESIS_SIZE", 64)),
                              fog=os.environ.get("GENESIS_FOG", "1") != "0")

    if "--no-tree" not in sys.argv:
        print(f"\n=== DECISION-TREE CONTROL ({n_maps} maps) ===\n")
        print(format_tree(tree_control(cfg, n_maps=n_maps)))


if __name__ == "__main__":
    main()
