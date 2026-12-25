# Conscience

Does strict policing stop simulated agents from evolving a dislike of cheating? If so, does it return once the police leave?

Agents repeatedly cooperate or cheat. They learn from inherited feelings, but only money decides who has children. "Conscience" is the share of agents who feel worse about cheating unseen than about cooperating, with money held equal.

We built it twice. Feelings are a small network in the neural version and a simple formula in the other.

![Cooperation and conscience over 3,500 generations, by world and version](figures/main.png)

## What we found

**Our first guess was wrong.** We expected less conscience under strict policing than patchy. It was no lower: 88% against 76% (neural), 88% against 53% (simple). Seeds vary too much to call strict better.

After strict policing ended, cooperation usually fell in steps in both versions: about 95%, then 50%, then 4%.

When strict policing returned, average conscience partly recovered: 36% to 66% (neural), 25% to 54% (simple).

## Where the versions disagree

The simple version falls more slowly. Runs at generation 3,000, after 1,500 generations without police:

| Cooperation | Neural | Simple |
|---|---|---|
| Near zero | 10 | 4 |
| Around 50% | 0 | 5 |
| 93% | 0 | 1 |

We haven't tested what causes the difference.

Under strict policing, 62% of neural agents disliked being cheated, against 10% of simple ones.

## What this can't tell you

- These are small programs, not people. Don't draw policy lessons from them.
- We can't say conscience caused the honesty. In the simple version, conscience doesn't reliably track cooperation.
- The quiz doesn't measure caring about the partner's money.
- Ten runs per world is few.

## Run it

Needs Python 3.

```
cd neural
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python checks.py
.venv/bin/python run.py small
```

Each version's README covers full runs. `figures/make_chart.py` redraws the chart (needs matplotlib).

**Planned but never run:** the exploratory sweep in `SPEC.md`.

## Who made this

AI tools wrote the code: Claude Code (`neural/`) and Codex (`simple/`), working from `SPEC.md`.

## Related work

- Wang et al. (2019). [Evolving Intrinsic Motivations for Altruistic Behavior](https://arxiv.org/abs/1811.05931). AAMAS 2019.
- Peysakhovich & Rand (2016). [Habits of Virtue: Creating Norms of Cooperation and Defection in the Laboratory](https://doi.org/10.1287/mnsc.2015.2168). *Management Science* 62(3), 631–647.

MIT license.
