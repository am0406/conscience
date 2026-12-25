"""The four checks from SPEC.md. Pass rules were fixed before the first run."""
import sys
from multiprocessing import Pool
import numpy as np
import sim


def money_only_life(police, partners, rounds, seeds=10):
    rngs = [np.random.default_rng([1000, s]) for s in range(seeds)]
    reward = np.tile(sim.MONEY, (seeds * sim.N, 1))
    _, coop, seen = sim.live(reward, [police] * seeds, rngs, partners, rounds)
    late = slice(partners * 3 // 4, None)
    return coop[:, late].sum(1), seen[:, late].sum(1)


def check1():
    c, n = money_only_life(0.9, 40, 10)
    rate = c / n
    gap = rate[:, 1] - rate[:, 0]
    se = gap.std(ddof=1) / len(gap) ** 0.5
    print(f"   coop when watched {rate[:,1].mean():.3f}, unwatched {rate[:,0].mean():.3f}; "
          f"gap {gap.mean():.3f} (SE {se:.3f}), positive in {(gap > 0).sum()}/10 seeds")
    return gap.mean() > 2 * se


def check2():
    c, n = money_only_life(0.0, 400, 1)
    rate = c.sum(1) / n.sum(1)
    print(f"   cheat rate {1 - rate.mean():.3f}, lowest seed {1 - rate.max():.3f}")
    return rate.max() < 0.5


def drift(seeds):
    out = sim.simulate([("none", "random_parents", s) for s in seeds], skip_life=True, every=500)
    return np.array([[row[8:11] + row[12:15] for row in run] for run in out], float)


def check3():
    """400 seeds, full length: drift makes single seeds swing, so few seeds say little."""
    # The shortcut must give the same quiz answers as the full simulation.
    one = [("none", "random_parents", 0)]
    a = sim.simulate(one, (5, 5, 5), 5)[0]
    b = sim.simulate(one, (5, 5, 5), 5, skip_life=True)[0]
    same = [r[8:11] + r[12:15] for r in a] == [r[8:11] + r[12:15] for r in b]
    with Pool(4) as pool:
        q = np.concatenate(pool.map(drift, np.array_split(np.arange(400), 16)))
    mean, se = q.mean(0), q.std(0, ddof=1) / len(q) ** 0.5
    for label, i in (("gen 1", 0), ("gen 1500", 3), ("gen 3500", 7)):
        print(f"   {label}: conscience, fear, grudge = "
              + ", ".join(f"{m:.3f} (SE {e:.3f})" for m, e in zip(mean[i], se[i]))
              + "  (last three: _avg quiz)")
    print(f"   shortcut matches full simulation: {same}")
    return same and np.abs(mean - 0.5).max() < 0.10


def check4():
    runs = [(w, c, 7) for w in sim.WORLDS for c in sim.CONTROLS]
    a, b = (sim.simulate(runs, (6, 6, 6), 3) for _ in range(2))
    alone = [sim.simulate([r], (6, 6, 6), 3)[0] for r in runs]
    other = sim.simulate([("strict", "feelings", 8)], (6, 6, 6), 3)[0]
    repeat, batch, differs = repr(a) == repr(b), repr(a) == repr(alone), repr(a[0]) != repr(other)
    print(f"   repeat identical: {repeat}; same alone or in a batch: {batch}; "
          f"other seed differs: {differs}")
    return repeat and batch and differs


if __name__ == "__main__":
    for i, check in enumerate((check1, check2, check3, check4), 1):
        print(f"Check {i}: {check.__doc__ or ''}".rstrip(), flush=True)
        ok = check()
        print("   PASS" if ok else "   FAIL: stopping", flush=True)
        if not ok:
            sys.exit(1)
