"""Exploratory sweep from SPEC.md.

python sweep.py        run, or resume, the whole sweep
python sweep.py time   time a small piece and estimate the whole
"""
import csv
import hashlib
import os
import sys
import time
from multiprocessing import Pool
import sim
from run import HERE, WORKERS

PHASES, SEEDS, BATCH = (1500, 1500, 500), 30, 5
PARTS = HERE / "sweep_parts"
OUT = HERE.parent / "results/neural_sweep.csv"
# Seed is the outer loop, so a partial sweep covers every setting evenly.
RUNS = [((p, m), "feelings", s) for s in range(SEEDS)
        for m in (0, 5, 15) for p in range(0, 100, 10)]
BATCHES = [RUNS[i:i + BATCH] for i in range(0, len(RUNS), BATCH)]


def part(i):
    return PARTS / f"{i:03d}.csv"


def job(i):
    """Simulate one batch. The rename means a part exists only if complete."""
    rows = [row for run in sim.simulate(BATCHES[i], PHASES) for row in run]
    tmp = part(i).with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        csv.writer(f).writerows([r[0], r[1][0] / 100, r[1][1] / 100, *r[2:]] for r in rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, part(i))


def main():
    PARTS.mkdir(exist_ok=True)
    # Never mix parts made by different versions of the code.
    code = hashlib.sha256((HERE / "sim.py").read_bytes()
                          + repr((PHASES, BATCHES)).encode()).hexdigest()
    stamp = PARTS / "code.txt"
    if any(PARTS.glob("*.csv")) and (not stamp.exists() or stamp.read_text() != code):
        sys.exit(f"The code changed since {PARTS} was started. Move that folder to start again.")
    stamp.write_text(code)
    todo = [i for i in range(len(BATCHES)) if not part(i).exists()]
    print(f"{len(BATCHES) - len(todo)}/{len(BATCHES)} batches already done", flush=True)
    start = time.perf_counter()
    with Pool(WORKERS) as pool:
        for n, _ in enumerate(pool.imap_unordered(job, todo), 1):
            spent = time.perf_counter() - start
            print(f"{len(BATCHES) - len(todo) + n}/{len(BATCHES)} batches, {spent / 3600:.2f} h, "
                  f"about {spent / n * (len(todo) - n) / 3600:.1f} h left", flush=True)
    tmp = OUT.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        f.write(",".join([sim.COLUMNS[0], "police_chance", "mistake_rate", *sim.COLUMNS[2:]]) + "\n")
        for i in range(len(BATCHES)):
            f.write(part(i).read_text())
    os.replace(tmp, OUT)
    print(f"Done: {OUT}")


def timed(i):
    sim.simulate(BATCHES[i], (75, 75, 25))


def estimate():
    with Pool(WORKERS) as pool:
        pool.map(abs, range(WORKERS))
        start = time.perf_counter()
        pool.map(timed, range(12), 1)
        spent = time.perf_counter() - start
    rate = 12 * BATCH * 175 / spent
    print(f"{12 * BATCH * 175} run-generations in {spent:.0f}s = {rate:.0f}/s; whole sweep "
          f"{len(RUNS) * sum(PHASES)} -> {len(RUNS) * sum(PHASES) / rate / 3600:.1f} h")


if __name__ == "__main__":
    if sys.argv[1:] == ["time"]:
        estimate()
    elif not sys.argv[1:]:
        main()
    else:
        sys.exit(__doc__)
