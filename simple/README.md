# Simple feelings experiment

From this folder, install requirements.txt in a Python 3.14 environment.
Run `python experiment.py` for checks alone or add `--pilot` for the two-seed
benchmark after the checks. The separate `--full` option uses ten seeds.
Either experiment replaces results/simple.csv. Generation numbers are
cumulative. Each row describes the sampled generation, every 25 generations.
The timer includes worker startup and CSV writing and excludes checks.

Each partner slot uses a fresh random matching, allowing repeats across slots.
Police presence is shared by each pair. Signal errors and action flips are
independent per agent. Tournaments sample three distinct agents with random
ordering for ties. Initial feelings are independent standard normals.

REINFORCE uses a learning rate of 0.1 averaged over partner rounds. Each
agent tracks a separate baseline per round position with smoothing factor
0.1. The policy gradient uses the original choice and rewards and histories
use realized actions. The quiz fixes money at zero and varies one indicator
at a time. Money-only agents are indifferent on all three comparisons.

The first two checks pool ten seed-level rates. The third checks a five
percentage point tolerance over 256 seeds at generations 25, 50, 75 and 100
using only neutral inheritance and mutation. The fourth compares two
25-generation simulations for identical output.
