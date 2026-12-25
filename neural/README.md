# neural/

Setup: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`

- `.venv/bin/python checks.py`: the four checks (exit code 1 if any fails)
- `.venv/bin/python run.py small`: 3 worlds, 2 seeds, 100 generations per phase, writes `neural/small_test.csv`
- `.venv/bin/python run.py full`: 3 worlds x 3 controls x 10 seeds, writes `results/neural.csv`
- `.venv/bin/python sweep.py`: the exploratory sweep (planned but never run), writes `results/neural_sweep.csv`. Finished batches are kept in `sweep_parts/`; run it again to resume.
- `.venv/bin/python sweep.py time`: times a small piece and estimates the whole sweep

## Choices SPEC.md leaves open
Constants, quiz inputs and check 2's length are now in SPEC.md under Decisions.

Made by the implementer:
- Police presence is shared by the pair. Each agent's watched signal is independent.
- REINFORCE uses the action the agent chose. Rewards and next-round memory use the action that happened.
- `mean_money` is per agent per round. Cooperation columns average over the whole life.
- The three agents in a parent contest are distinct.
- Main quiz answers are compared before the final tanh, which keeps the order and avoids rounding ties.
- Money-only agents have no feelings, so their quiz columns are blank.
- `gen` counts from 1 across all phases. Rows are written for generation 1 and every 25th.
- Check 1 and 2 measure the last quarter of life. Pass rules are in `checks.py`.
