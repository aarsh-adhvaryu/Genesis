"""headroom.py - is there anything to win here? Run this before spending GPU time on training.

    python -m genesis.experiments.headroom            the world the controller is trained in
    python -m genesis.experiments.headroom --sweep    the same measurement in 11 different worlds

If choosing perfectly between the planners would save almost nothing, no amount of training will find
a reason to choose. The bar we set in advance is GATE. Settings: GENESIS_SIZE (64), GENESIS_MAPS (96)
and GENESIS_FOG (1).
"""

from __future__ import annotations

import os
import sys

from genesis.config import make_env_config
from genesis.experiments.baselines import format_report, portfolio_report

GATE = 0.20


def sweep_worlds(size: int) -> list[tuple[str, dict]]:
    """(name, make_env_config overrides) for each world in the sweep."""
    b0 = float(6 * size)
    return [
        ("as trained", {}),
        ("no fog", {"fog": False}),
        ("mild terrain (cost 2)", {"terrain_cost": 2.0}),
        ("severe terrain (cost 24)", {"terrain_cost": 24.0}),
        ("big terrain patches", {"terrain_block": 24}),
        ("always rough", {"terrain_frac_min": 0.5, "terrain_frac_max": 0.6}),
        ("denser walls", {"wall_density_max": 0.35}),
        ("mazes only", {"topologies": (2,)}),
        ("combs only", {"topologies": (3,)}),
        ("small battery (x0.6)", {"b0": b0 * 0.6}),
        ("large battery (x2)", {"b0": b0 * 2.0}),
    ]


def sweep(size: int, n_maps: int) -> None:
    rows = []
    for name, overrides in sweep_worlds(size):
        rep = portfolio_report(make_env_config(size, **overrides), n_maps=n_maps, seed=0)
        rows.append((rep["headroom"], name, rep))
        print(f"  {name:<26} headroom {rep['headroom'] * 100:+6.1f}%   best {rep['best_single']:<9}"
              f" solved by any {rep['any_solved_frac'] * 100:5.1f}%", flush=True)
    print(f"\nranked (bar = {GATE * 100:.0f}%)")
    for headroom, name, rep in sorted(rows, key=lambda r: -r[0]):
        picks = ", ".join(f"{k} {v * 100:.0f}%" for k, v in rep["oracle_pick_frac"].items())
        print(f"  {'PASS' if headroom >= GATE else 'fail'}  {headroom * 100:+6.1f}%  {name:<26}"
              f" oracle picks {picks}")


def main():
    size = int(os.environ.get("GENESIS_SIZE", 64))
    n_maps = int(os.environ.get("GENESIS_MAPS", 96))
    if "--sweep" in sys.argv:
        print(f"{size}x{size}, {n_maps} maps per world\n")
        sweep(size, n_maps)
        return
    fog = os.environ.get("GENESIS_FOG", "1") != "0"
    rep = portfolio_report(make_env_config(size, fog=fog), n_maps=n_maps, seed=0)
    print(f"{size}x{size}, fog {'on' if fog else 'off'}\n\n{format_report(rep)}")
    print(f"\nbar {GATE * 100:.0f}%: {'PASS' if rep['headroom'] >= GATE else 'FAIL'}")


if __name__ == "__main__":
    main()
