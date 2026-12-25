# Conscience

Does strict policing stop simulated agents from evolving a dislike of cheating? If so, does it return once the police leave?

Agents repeatedly choose to cooperate or cheat. They learn from inherited feelings, but only money decides who has children. "Conscience" is the share of agents who feel worse about cheating unseen than about cooperating, with money held equal.

![Cooperation and conscience over 3,500 generations in three worlds](figures/main.png)

## What we found

**Our first guess was wrong.** We expected less conscience under strict policing than patchy policing. It was no lower: 88% against 76% in the neural version, and 88% against 53% in the simple one. Seeds vary too much to say strict policing is better.

- With no police, conscience stayed rare for the first 1,500 generations.
- When strict policing stopped, average conscience and cooperation both fell.
- When it returned, conscience partly recovered, but averaged less than before.

## Where the two versions disagree

Feelings are a small network in one version and a simple formula in the other.

- After strict policing ended, cooperation fell to 4% in the neural version but 37% in the simple one.
- Under strict policing, 62% of neural agents disliked being cheated, against 10% of simple agents.
- When patchy policing returned, average conscience rose in the neural version but not in the simple one. This gap could be chance.

We haven't found out why.

## What this can't tell you

These are small programs, not people. "Feelings" are numbers, and "conscience" is one quiz question. There is no culture, upbringing or reputation. Ten runs per world is few. Don't draw policy lessons from this.

## Run it

Needs Python 3.

```
cd neural
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python checks.py
.venv/bin/python run.py small
```

See `neural/README.md` and `simple/README.md` for full runs. `figures/make_chart.py` redraws the chart and needs matplotlib.

**Planned but never run:** the exploratory sweep in `SPEC.md`. It has no results.

## Who made this

AI tools wrote the code: Claude Code (`neural/`) and Codex (`simple/`), working from `SPEC.md`.

## Related work

- Wang et al. (2019). [Evolving Intrinsic Motivations for Altruistic Behavior](https://arxiv.org/abs/1811.05931). AAMAS 2019. Evolves learning agents' inner rewards.
- Peysakhovich & Rand (2016). [Habits of Virtue: Creating Norms of Cooperation and Defection in the Laboratory](https://doi.org/10.1287/mnsc.2015.2168). *Management Science* 62(3), 631–647. Tests how rules shape later cooperation in people.

MIT license.
