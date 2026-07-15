"""render.py — minimal grid visualization (headless / WSL-friendly: saves PNG files).

Renders a SearchState as an image: empty / wall / goal / agent, with an optional visit-count
heat overlay. The trajectory/GIF replay for whole episodes builds on this in the PPO slice.
Interactive windows don't work well under WSL, so everything writes to a file you open in VSCode.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless backend: render to file, no display needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from genesis.state import SearchState

# index -> color: 0 empty, 1 wall, 2 goal, 3 agent, 4 trail (visited), 5 fog (unknown-to-agent),
# 6 agent-ON-goal (success — gold, so reaching the goal is visible instead of red covering green)
_CMAP = ListedColormap(["#ffffff", "#333333", "#2ca02c", "#d62728", "#aad4ff", "#c8c8c8", "#f5b301"])


def draw_grid(state: SearchState, ax, title: str | None = None, show_trail: bool = False,
              show_fog: bool = False) -> None:
    """Draw one (unbatched) SearchState onto a matplotlib axis.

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


def animate_states(states: list, out_path: str, *, fps: int = 6, show_trail: bool = True,
                   show_fog: bool = False, title: str | None = None) -> str:
    """Write a list of per-step (unbatched) SearchStates to an animated GIF (WSL-friendly, no ffmpeg).

    Each frame is one step of an episode — watch the agent move through the maze (and, with
    show_fog, watch the map reveal). Uses matplotlib's PillowWriter (Pillow only).
    """
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig, ax = plt.subplots(figsize=(5, 5))

    hold = 2 * fps  # repeat the final frame ~2s so the ending is visible before the loop restarts

    def frame(i):
        i = min(i, len(states) - 1)
        ax.clear()
        t = f"{title + ' — ' if title else ''}step {i}/{len(states) - 1}"
        draw_grid(states[i], ax, title=t, show_trail=show_trail, show_fog=show_fog)
        return []

    anim = FuncAnimation(fig, frame, frames=len(states) + hold, blit=False)
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out_path


def episode_gif_bytes(states: list, *, fps: int = 6, show_trail: bool = True,
                      show_fog: bool = False, title: str | None = None, max_frames: int = 60) -> bytes:
    """Render an episode to GIF bytes in memory (no file) — for the live web dashboard.

    Returns (gif_bytes, playback_ms). Frames are subsampled to <= max_frames so long episodes stay
    snappy. Uses PIL directly (matplotlib frame -> PNG -> PIL -> GIF), so nothing touches disk.
    """
    import io

    from PIL import Image

    idx = list(range(len(states)))
    if len(idx) > max_frames:  # even subsample, always keep the last (final) frame
        step = len(idx) / max_frames
        idx = sorted({int(i * step) for i in range(max_frames)} | {len(states) - 1})

    imgs = []
    for i in idx:
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        draw_grid(states[i], ax, title=f"{(title + ' — ') if title else ''}step {i}/{len(states) - 1}",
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


def save_grid(state: SearchState, path: str, title: str | None = None, show_trail: bool = False) -> str:
    """Render a single state to `path` (PNG). Returns the path."""
    fig, ax = plt.subplots(figsize=(4, 4))
    draw_grid(state, ax, title, show_trail=show_trail)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def save_grid_panel(states: SearchState, path: str, n: int = 4, titles=None) -> str:
    """Render the first `n` states of a BATCHED SearchState (leading axis) in a row. Returns path."""
    import jax

    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    for i in range(n):
        one = jax.tree_util.tree_map(lambda x, i=i: x[i], states)
        draw_grid(one, axes[i], titles[i] if titles else f"map {i}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
