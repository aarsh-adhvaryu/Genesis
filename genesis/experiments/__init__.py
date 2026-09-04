"""genesis.experiments — the measurement layer.

Nothing here trains anything. These modules answer "compared to what?", which is the question every
number in the paper has to survive:

  baselines.py  fixed single-algorithm policies, the SBS, and the VBS oracle
  headroom.py   the gate: how much could PERFECT algorithm selection possibly win?
  selection.py  what the trained controller actually does, and whether a decision tree does it too
"""
