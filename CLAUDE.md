# Working on GENESIS

`README.md` says what the project is, how to run it and where things are. This file holds only the
conventions.

**Status:** the research question is open. Do not start a new experiment, a long training run or a
new direction unless Aarsh asks for it.

## How to work
- **Teach as you go.** Aarsh is learning reinforcement learning. Explain the idea first, then the
  code. When code implements a formula, put the formula in a comment.
- **At a real fork, stop and ask.** Show at least two options with their trade-offs and a
  recommendation. One question at a time.
- **One unit at a time.** Build it, check it, then move on.
- Ask before anything that cannot be undone, such as a force-push or deleting runs.

## Code
- JAX, Equinox, Optax, Distrax and chex. No PyTorch or TensorFlow in the training loop.
- Anything that runs per step must work under `jit` and `vmap`: fixed shapes, no Python loops.
- The environment, the measurements and training all build their world with `config.make_env_config`.
- Before committing: `JAX_PLATFORMS=cpu python -m pytest` and `ruff check .`

## Results
- Every number in a document must come from a script that can be run again.
- Choose settings on one set of maps and report on another.
- Report more than one seed, or say plainly that there is only one.
- Run `genesis.experiments.headroom` before a long training run.
- An oracle that picks after seeing the results is partly lucky. Treat its gap as an upper bound.

## Machine
- The code runs in WSL2 (Ubuntu 24.04) at `~/Genesis`, Python 3.12, on an RTX 5070 Ti laptop GPU with
  12 GB.
- Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` for GPU runs.
- The laptop has rebooted under GPU load before (July 2026). Compiling 128x128 maps also once ran WSL
  out of memory, fixed with `memory=24GB` and `swap=16GB` in `.wslconfig`. Do a short full-size run
  before a long one.
