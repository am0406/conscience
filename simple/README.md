# Simple feelings experiment

From this folder, install requirements.txt in a Python 3.14 environment.
Run `python experiment.py` for checks alone or add `--pilot` for the two-seed
benchmark after the checks. The separate `--full` option uses ten seeds.
Both modes write to `results/simple.csv` at the repository root. Generation numbers are
cumulative. Each row describes the sampled generation, every 25 generations.
The timer includes worker startup and CSV writing and excludes checks.

Each partner slot uses a fresh random matching, allowing repeats across slots.
Police presence is shared by each pair. Signal errors and action flips are
independent per agent. Tournaments sample three distinct agents with random
ordering for ties. Initial feelings
and hidden weights have standard deviation 0.5, output weights 0.25,
including biases. All are drawn from centered normal distributions.

REINFORCE sums gradients across partner rounds with learning rate 0.05.
Each agent moves one baseline from its initial zero toward the mean discounted
return by 20% after each partner. The gradient uses the original choice and
rewards and histories use realized actions. The main quiz fixes both payoffs
at 2. The secondary quiz averages each agent's tanh output differences across
(2, 2), (0, 0) and (3, -1) before testing for negative values. Money-only
agents are indifferent on all three comparisons.

Check 2 uses 400 one-round partners. The first two checks pool ten seed-level rates. The third checks a five
percentage point tolerance over 256 seeds at generations 25, 50, 75 and 100
using only neutral inheritance and mutation. The fourth compares two
25-generation simulations for identical output.
