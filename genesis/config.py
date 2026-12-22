"""config.py - EnvConfig, the fixed description of one kind of world, and the world we train in.

EnvConfig is a frozen dataclass of plain Python numbers, not JAX arrays. `height` and `width` set
array SHAPES, and JAX compiles once per shape, so they must be known before compiling. Frozen also
means hashable, which lets a config be passed to `jax.jit` as a static argument.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EnvConfig:
    # --- size and episode length ---
    height: int = 32
    width: int = 32
    max_steps: int = 256          # an episode ends after this many actions

    # --- reward ---
    r_goal: float = 50.0          # paid once, on reaching the goal
    time_penalty: float = 0.01    # paid every action
    # "Getting warmer" reward: shaping_coef * (distance before - distance after). It cancels out
    # over a back-and-forth, so it cannot be farmed. 0 = off.
    shaping_coef: float = 0.0

    # --- map families: 0 random, 1 rooms, 2 maze, 3 comb. Leave one out to test on unseen maps. ---
    topologies: tuple = (0, 1, 2)
    wall_density_min: float = 0.0   # random: P(cell is a wall)
    wall_density_max: float = 0.25
    n_rooms_min: int = 2            # rooms: n x n rooms (at most generate._MAX_ROOMS)
    n_rooms_max: int = 4
    door_prob_min: float = 0.6      # rooms: P(door) for each shared wall
    door_prob_max: float = 1.0
    maze_bias_min: float = 0.25     # maze: P(carve up rather than left)
    maze_bias_max: float = 0.75
    braid_min: float = 0.0          # all: P(a dead end is opened into a loop)
    braid_max: float = 0.4
    # Flood-fill rounds used to guarantee a solvable map. 0 = the exact bound (height * width),
    # which is slow on large maps; a cap such as 4 * (height + width) is still always solvable.
    floodfill_iters: int = 0

    # --- rough ground: some patches cost more to walk on ---
    terrain_enabled: bool = False
    terrain_cost: float = 8.0       # cost multiplier of a rough cell
    terrain_frac_min: float = 0.0   # how much of the map is rough, drawn fresh for each map
    terrain_frac_max: float = 0.6
    terrain_block: int = 8          # patches are about this many cells wide

    # --- fog: the robot only knows the cells it has sensed ---
    fog_enabled: bool = False
    sensor_radius: int = 2          # seen for free while moving
    burst_radius: int = 6           # seen by paying for Sense
    occ_crop: int = 9               # side of the local map shown to the controller (odd)

    # --- battery ---
    b0: float = 100.0               # energy at the start of an episode

    def __post_init__(self) -> None:
        assert self.height > 0 and self.width > 0, "grid dims must be positive"
        assert self.max_steps > 0, "max_steps must be positive"
        assert self.shaping_coef >= 0.0, "shaping_coef must be non-negative"
        assert 0.0 <= self.wall_density_min <= self.wall_density_max < 1.0, "bad wall-density range"
        assert self.topologies and set(self.topologies) <= {0, 1, 2, 3}, "bad topology set"
        assert 2 <= self.n_rooms_min <= self.n_rooms_max <= 4, "n_rooms must be in [2, 4]"
        assert 0.0 <= self.door_prob_min <= self.door_prob_max <= 1.0, "bad door-prob range"
        assert 0.0 < self.maze_bias_min <= self.maze_bias_max < 1.0, "bad maze-bias range"
        assert 0.0 <= self.braid_min <= self.braid_max <= 1.0, "bad braid range"
        assert self.occ_crop % 2 == 1, "occ_crop must be odd (centred on the robot)"
        assert 0 <= self.sensor_radius <= self.burst_radius, "bad fog radii"
        # A* is only guaranteed optimal if its distance estimate never overestimates, which needs
        # every step to cost at least 1.
        assert self.terrain_cost >= 1.0, "terrain_cost must be >= 1"
        assert 0.0 <= self.terrain_frac_min <= self.terrain_frac_max <= 1.0, "bad terrain range"
        assert self.terrain_block >= 1, "terrain_block must be >= 1"
        # Reaching the goal must be worth far more than the time penalties it costs, or giving up
        # early would pay.
        ratio = self.r_goal / (self.max_steps * self.time_penalty)
        assert 10.0 <= ratio <= 50.0, (
            f"r_goal / (max_steps * time_penalty) = {ratio:.1f}, must be in [10, 50]"
        )


def make_env_config(size: int = 32, *, fog: bool = True, **overrides) -> EnvConfig:
    """The world the controller is trained in, at a given size.

    Training and measurement both build their world here, so a measurement can never silently
    describe a different world from the one the controller was trained in.
    """
    base = dict(
        height=size, width=size, max_steps=4 * size, r_goal=float(size), time_penalty=0.01,
        shaping_coef=0.05, wall_density_max=0.15, topologies=(0, 1, 2, 3),
        floodfill_iters=4 * (size + size), fog_enabled=fog, b0=float(6 * size),
        terrain_enabled=True, terrain_cost=8.0, terrain_frac_min=0.0, terrain_frac_max=0.6,
        terrain_block=8,
    )
    base.update(overrides)
    return EnvConfig(**base)
