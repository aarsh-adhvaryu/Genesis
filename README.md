# GENESIS

A robot is dropped into a map it has never seen, with one battery. Looking around, planning a route
and walking all drain it. A small neural network, trained with PPO, decides at every step which of
the three to do.

The robot already knows how to plan and walk. The network only learns **when** to do what.

> **Status (December 2026):** the environment, planners, training and measurements work. The research
> question is being rethought, so there is no active experiment plan in this repository.

## The six actions

| Action | What it does | Energy |
|---|---|---|
| Plan-A\*, Plan-Dijkstra, Plan-Greedy | Search for a route on the part of the map known so far | 0.05 per cell expanded |
| Follow | Walk up to 8 cells of the planned route | 1 per step; 8x on rough ground; more on cells already visited |
| Sense | Reveal the area around the robot | 5 |
| Idle | Nothing | Small |

Maps are random and always solvable: scattered walls, rooms, mazes, or "combs" full of dead ends.
Planning assumes unknown cells are free, so a route can run into a wall nobody had seen. The robot
then has to plan again.

## Getting started

Python 3.12. `requirements.lock.txt` pins the versions verified on the GPU (CUDA 12).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock.txt

JAX_PLATFORMS=cpu python -m pytest                  # tests, a few minutes on CPU

GENESIS_SIZE=32 python -m genesis.train             # train; saved in runs/32
python -m genesis.watch runs/32/ckpt --fog          # watch it at http://localhost:8000
python -m genesis.experiments.headroom              # is there anything to win in this world?
```

Run the same training command again to continue an interrupted run. All settings are listed at the
top of `genesis/train.py`.

## Where things are

```
genesis/
  config.py      the settings of a world, and the world we train in
  grid.py        shared constants
  generate.py    random, always-solvable maps
  search.py      A*, Dijkstra and greedy search with a limit on how much they may think
  env.py         the environment: actions, energy, reward, what the network sees
  network.py     the network
  normalizer.py  keeps the network's inputs on a common scale
  ppo.py         the learning algorithm
  train.py       the training loop
  runs.py        logs, checkpoints, continuing a run
  render.py      drawing
  watch.py       live dashboard in the browser
  experiments/
    baselines.py   fixed policies and the per-map oracle
    headroom.py    how much could perfect choices save?
tests/
```

A good reading order is `config.py`, `env.py`, `search.py`, `train.py`.

## What we have learned so far

Measured in August 2026 unless noted. The trained agents are single runs (one seed), so treat their numbers as
indications.

- **The network did not learn to choose between planners, because there was little to gain.** On 64x64
  maps with fog, choosing the best planner for every map would save only about 5% over always using
  the best single one (5.5% in August, 4.8% when measured again in December). Across 11 variations of the world the most was 11.3%, below the 20% bar set in
  advance. Dijkstra was never the best choice.
- **It did learn when to look.** With fog, on 128x128 maps, sensing made up 6.5% of its actions on
  open maps and 27.6% on cluttered ones. Nobody programmed that.
- **Fog matters.** Without it the network solved more maps (81.6% against 71.1%), but it planned once
  and then idled for more than half of its actions.

## Older versions

Everything removed in the December 2026 cleanup (the 13-primitive agent, the PAIRED curriculum, the
planner-choice analysis and the old design documents) is kept under the git tag `before-cleanup`:

```bash
git checkout before-cleanup
```

Checkpoints trained before the cleanup also need that tag.
