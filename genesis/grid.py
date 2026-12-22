"""grid.py - constants shared by the map generator, the search kernel and the environment.

Positions are (row, col). A direction id is an index into DELTAS.
"""

from __future__ import annotations

import jax.numpy as jnp

# cell values of a map: 0 = empty
WALL = jnp.int8(1)
GOAL = jnp.int8(2)

# direction id -> (drow, dcol):  0 up, 1 down, 2 left, 3 right
DELTAS = jnp.array([[-1, 0], [1, 0], [0, -1], [0, 1]], dtype=jnp.int32)
