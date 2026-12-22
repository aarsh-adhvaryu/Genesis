"""render.py - draw a state, and turn an episode into a GIF in memory (for watch.py)."""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")  # no display needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from PIL import Image  # noqa: E402

from genesis.env import State  # noqa: E402

# index -> color: 0 empty, 1 wall, 2 goal, 3 agent, 4 trail (visited), 5 fog (unknown-to-agent),
# 6 agent-ON-goal (success - gold, so reaching the goal is visible instead of red covering green)
_CMAP = ListedColormap(["#ffffff", "#333333", "#2ca02c", "#d62728", "#aad4ff", "#c8c8c8", "#f5b301"])


def draw_grid(state: State, ax, title: str | None = None, show_trail: bool = False,
              show_fog: bool = False) -> None:
    """Draw one (unbatched) State onto a matplotlib axis.

    show_trail=True shades cells with visit_count>0 (the agent's path) in light blue.
    show_fog=True renders the AGENT'S-EYE VIEW: cells it hasn't sensed (known==False) are drawn as
    grey fog, so an episode replay shows the map revealing as the agent explores. The goal is always
    shown (the compass reveals its direction) and the agent/trail draw on top.
    """
    g = np.asarray(state.grid).astype(int).copy()
    if show_fog:
        known = np.asarray(state.known)
        g[(~known) & (g != 2)] = 5  # fog over unsensed cells; keep the goal marker visible
    if show_trail:
        visited = np.asarray(state.visit_counts) > 0
        g[(visited) & (g == 0)] = 4  # trail only over empty cells (don't hide walls/goal)
    ar, ac = (int(x) for x in np.asarray(state.agent_pos))
    gr, gc = (int(x) for x in np.asarray(state.goal_pos))
    # agent drawn on top; standing ON the goal renders gold (success) instead of red-covering-green
    g[ar, ac] = 6 if (ar, ac) == (gr, gc) else 3
    ax.imshow(g, cmap=_CMAP, vmin=0, vmax=6, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def episode_gif_bytes(states: list, *, fps: int = 6, show_trail: bool = True,
                      show_fog: bool = False, title: str | None = None, max_frames: int = 60) -> tuple[bytes, int]:
    """Render an episode to GIF bytes in memory (no file) - for the live web dashboard.

    Returns (gif_bytes, playback_ms). Frames are subsampled to <= max_frames so long episodes stay
    snappy. Uses PIL directly (matplotlib frame -> PNG -> PIL -> GIF), so nothing touches disk.
    """
    idx = list(range(len(states)))
    if len(idx) > max_frames:  # even subsample, always keep the last (final) frame
        step = len(idx) / max_frames
        idx = sorted({int(i * step) for i in range(max_frames)} | {len(states) - 1})

    imgs = []
    for i in idx:
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        draw_grid(states[i], ax, title=f"{(title + ' - ') if title else ''}step {i}/{len(states) - 1}",
                  show_trail=show_trail, show_fog=show_fog)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=85)
        plt.close(fig)
        buf.seek(0)
        imgs.append(Image.open(buf).convert("RGB"))

    # per-frame durations: normal speed, but HOLD the final frame ~2s so the ending (agent on the
    # gold goal) is actually visible before the GIF loops back to the start
    durations = [int(1000 / max(fps, 1))] * len(imgs)
    durations[-1] = 2000
    out = io.BytesIO()
    imgs[0].save(out, format="GIF", save_all=True, append_images=imgs[1:],
                 duration=durations, loop=0)
    # return the total playback time too, so the live dashboard can let a replay FINISH before
    # swapping in the next episode (otherwise the page cuts the movie mid-scene)
    return out.getvalue(), sum(durations)
