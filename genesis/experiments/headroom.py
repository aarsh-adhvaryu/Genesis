"""headroom.py — THE GATE. How much could perfect algorithm selection possibly win here?

Run this BEFORE spending GPU hours on training. The 2026-08-18 audit found the project's failure
mode was a slow loop: change the environment -> train 8 hours -> discover the agent learned nothing
-> guess again. The controller was not underperforming; it sat ~3 points under the ceiling of the
tools it was given, and perfect per-map algorithm selection was worth +3.8%. There was nothing to
learn, and no amount of training was going to invent it.

This turns that 8-hour gamble into a minutes-long measurement:

    python -m genesis.experiments.headroom              # the current training config
    python -m genesis.experiments.headroom --sweep      # which env knobs CREATE headroom?

PRE-REGISTERED GATE: do not retrain until a config clears GATE_GAP. Selection cannot emerge from an
environment that does not reward it, so the gap is a property of the WORLD, measurable with no
learned policy in the loop at all.
"""

from __future__ import annotations

import os
import sys

from genesis.experiments.baselines import format_report, portfolio_report
from genesis.train_v2 import make_env_config

GATE_GAP = 0.20     # pre-registered: retrain only when perfect selection is worth >20%


def gate(cfg, *, n_maps: int = 96, seed: int = 0) -> dict:
    rep = portfolio_report(cfg, n_maps=n_maps, seed=seed)
    rep["passes_gate"] = rep["gap"] >= GATE_GAP
    return rep


def _sweep(size: int, n_maps: int):
    """Which knobs create a decision worth making? Each row is a candidate world.

    Only knobs reachable from EnvConfig are swept here -- the structural changes (anytime partial
    plans, weighted-A*, plan budget as an action) are code, not config, and are Phase 1.
    """
    cands = [
        ("baseline (as trained)",            dict()),
        ("fog OFF",                          dict(fog=False)),
        ("terrain_cost 2 (mild)",            dict(terrain_cost=2.0)),
        ("terrain_cost 24 (severe)",         dict(terrain_cost=24.0)),
        ("terrain_block 24 (big patches)",   dict(terrain_block=24)),
        ("terrain always rough (0.5-0.6)",   dict(terrain_frac_min=0.5, terrain_frac_max=0.6)),
        ("bimodal-ish walls (<=0.35)",       dict(wall_density_max=0.35)),
        ("mazes only",                       dict(topologies=(2,))),
        ("comb traps only",                  dict(topologies=(3,))),
        ("tight budget (b0 x0.6)",           dict(b0=float(6 * size) * 0.6)),
        ("loose budget (b0 x2)",             dict(b0=float(6 * size) * 2.0)),
    ]
    rows = []
    for name, over in cands:
        fog = over.pop("fog", True)
        try:
            cfg = make_env_config(size, fog=fog, **over)
            rep = portfolio_report(cfg, n_maps=n_maps, seed=0)
        except Exception as e:                       # a knob can violate an EnvConfig assertion
            print(f"  {name:<34} SKIPPED ({type(e).__name__}: {e})", flush=True)
            continue
        rows.append((rep["gap"], name, rep))
        print(f"  {name:<34} gap {rep['gap']*100:+7.1f}%   SBS={rep['sbs']:<9}"
              f" solved-by-any {rep['any_solved_frac']*100:5.1f}%", flush=True)
    print(f"\n=== ranked by headroom (gate = {GATE_GAP*100:.0f}%) ===")
    for gap, name, rep in sorted(rows, reverse=True):
        flag = "PASSES" if gap >= GATE_GAP else "      "
        print(f"  {flag}  {gap*100:+7.1f}%  {name}   (VBS picks: " +
              ", ".join(f"{k} {v*100:.0f}%" for k, v in rep["vbs_pick_frac"].items()) + ")")
    if not any(g >= GATE_GAP for g, _, _ in rows):
        print(f"\nNo config knob clears the gate. That is the Phase 1 result: headroom needs the\n"
              f"STRUCTURAL changes (anytime partial plans, weighted-A*, plan budget as an action),\n"
              f"not a config sweep. See docs/Audit_and_Tier1_Plan_2026-08.md.")


def main():
    size = int(os.environ.get("GENESIS_SIZE", 64))
    n_maps = int(os.environ.get("GENESIS_MAPS", 96))
    if "--sweep" in sys.argv:
        print(f"HEADROOM SWEEP @ {size}x{size}, {n_maps} maps/config\n")
        _sweep(size, n_maps)
        return
    fog = os.environ.get("GENESIS_FOG", "1") != "0"
    cfg = make_env_config(size, fog=fog)
    print(f"HEADROOM @ {size}x{size} fog={fog}\n")
    rep = gate(cfg, n_maps=n_maps)
    print(format_report(rep))
    print(f"\ngate ({GATE_GAP*100:.0f}%): {'PASS - retraining is justified' if rep['passes_gate'] else 'FAIL - do not retrain; change the world first'}")


if __name__ == "__main__":
    main()
