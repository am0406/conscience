"""python run.py small | full"""
import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import sim

HERE = Path(__file__).resolve().parent
WORKERS = 4  # performance cores on an M4


def job(args):
    start = time.perf_counter()
    rows = sim.simulate(*args)
    return rows, time.perf_counter() - start


def main(mode):
    if mode == "small":
        path, phases, controls, seeds, batch = HERE / "small_test.csv", (100,) * 3, ["feelings"], 2, 2
    else:
        path, phases, controls, seeds, batch = (HERE.parent / "results/neural.csv",
                                                (1500, 1500, 500), sim.CONTROLS, 10, 5)
        if path.exists():
            sys.exit(f"{path} already exists; move it first")
    runs = [(w, c, s) for c in controls for w in sim.WORLDS for s in range(seeds)]
    jobs = [(runs[i:i + batch], phases) for i in range(0, len(runs), batch)]
    start = time.perf_counter()
    with open(path, "w", newline="") as f, Pool(WORKERS) as pool:
        out = csv.writer(f)
        out.writerow(sim.COLUMNS)
        for i, (results, secs) in enumerate(pool.imap_unordered(job, jobs), 1):
            for rows in results:
                out.writerows([["" if x != x else x for x in row] for row in rows])
            f.flush()
            print(f"{i}/{len(jobs)} batches, last took {secs:.0f}s, "
                  f"elapsed {time.perf_counter() - start:.0f}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("small", "full"):
        sys.exit(__doc__)
    main(sys.argv[1])
