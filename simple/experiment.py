"""Run with --pilot or --full. Without arguments only the checks run."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

N = 200
POLICE = dict(strict=.9, patchy=.3, none=0)
CONTROLS = ('selection', 'money-only', 'random-parents')
HEADER = ('version,world,control,seed,phase,gen,coop_rate,coop_when_unwatched,'
          'conscience_share,fear_share,grudge_share,mean_money,'
          'conscience_share_avg,fear_share_avg,grudge_share_avg')


def lifetime(rng, genes, police, rounds=10, partners=40):
    # Last input is the constant for the hidden bias.
    w = rng.normal(0, .5, (5, N, 16))
    v = rng.normal(0, .25, (N, 16))
    bias = rng.normal(0, .25, N)
    baseline = np.zeros(N)
    total = np.zeros(N)
    counts = np.zeros(4)
    x = np.ones((rounds, 5, N))
    h = np.empty((rounds, N, 16))
    score = np.empty((rounds, N))
    intended = np.empty((rounds, N), bool)
    returns = np.empty_like(score)
    if genes is not None:
        own, other, cheat, grudge, fear, offset = genes.T

    for _ in range(partners):
        order = rng.permutation(N)
        partner = np.empty(N, int)
        partner[order] = order.reshape(-1, 2)[:, ::-1].ravel()
        present = np.empty((rounds, N), bool)
        present[:, order] = (rng.random((rounds, N//2)) < police).repeat(2, axis=1)
        watched = present ^ (rng.random(score.shape) < .2)
        flips = rng.random(score.shape) < .05
        draws = rng.random(score.shape)
        x[:, 0] = watched
        x[0, 1:4] = 0
        for t in range(rounds):
            np.tanh(np.einsum('in,inh->nh', x[t], w), out=h[t])
            logits = np.einsum('nh,nh->n', h[t], v) + bias
            prob = 1 / (1 + np.exp(-logits))
            intended[t] = choice = draws[t] < prob
            # Score the sampled decision. The environment sees the flipped action.
            score[t] = choice - prob
            action = choice ^ flips[t]
            peer = action[partner]
            caught = ~action & present[t]
            money = 3 * peer - action - 3 * caught
            total += money
            returns[t] = money if genes is None else np.tanh(
                own * money + other * money[partner] + cheat * ~action
                + grudge * ~peer + fear * caught + offset)
            if t + 1 < rounds:
                x[t+1, 1:4] = peer, ~peer, ~action

        counts += (intended.sum(), (~watched).sum(),
                   (intended & ~watched).sum(), (intended & watched).sum())
        for t in range(rounds-2, -1, -1):
            returns[t] += .9 * returns[t+1]
        advantage = returns - baseline
        baseline += .2 * (returns.mean(axis=0) - baseline)
        score *= .05 * advantage
        hidden_grad = score[:, :, None] * v * (1 - h*h)
        w += np.einsum('tin,tnh->inh', x, hidden_grad)
        v += np.einsum('tn,tnh->nh', score, h)
        bias += score.sum(axis=0)
    coop, unseen, cu, cw = counts
    size = partners * rounds * N
    return total, (coop/size, cu/unseen, cw/(size-unseen))


def quiz(genes):
    if genes is None:
        return (0.,) * 6
    own, other, cheat, grudge, fear, bias = genes.T
    differences = []
    for mine, theirs in ((2, 2), (0, 0), (3, -1)):
        base = own * mine + other * theirs
        a = np.tanh(base + bias)
        b = np.tanh(base + cheat + bias)
        c = np.tanh(base + cheat + fear + bias)
        d = np.tanh(base + grudge + bias)
        differences.append(np.stack((b-a, c-b, d-a)))
    main = (differences[0] < 0).mean(axis=1)
    secondary = (np.mean(differences, axis=0) < 0).mean(axis=1)
    return (*main, *secondary)


def offspring(rng, genes, money, random_parents):
    if random_parents:
        parents = rng.integers(N, size=N)
    else:
        contestants = rng.random((N, N)).argpartition(2, axis=1)[:, :3]
        parents = contestants[np.arange(N), money[contestants].argmax(axis=1)]
    return genes[parents] + rng.normal(0, .05, genes.shape)


def simulate(job):
    world, control, seed, lengths = job
    rng = np.random.default_rng(seed)
    genes = None if control == 'money-only' else rng.normal(0, .5, (N, 6))
    rows = []
    gen = 0
    for phase, length in enumerate(lengths, 1):
        for _ in range(length):
            gen += 1
            money, rates = lifetime(rng, genes, 0 if phase == 2 else POLICE[world])
            if gen % 25 == 0:
                shares = quiz(genes)
                rows.append(('simple', world, control, seed, phase, gen,
                             *rates[:2], *shares[:3], money.mean(), *shares[3:]))
            if genes is not None:
                genes = offspring(rng, genes, money, control == 'random-parents')
    return rows


def check(name, values, passed):
    print(name, values, flush=True)
    if not passed:
        raise SystemExit('Failed: ' + name)


def checks():
    def rates(p, rounds, partners=40):
        return np.mean([lifetime(np.random.default_rng(i), None, p, rounds, partners)[1]
                        for i in range(10)], axis=0)

    _, u, w = rates(.9, 10)
    check('1 watched vs unwatched', (float(w), float(u)), w > u)
    c = rates(0, 1, 400)[0]
    check('2 one-round cheating', 1-c, c < .5)
    # Neutral reproduction is independent of lifetimes, so skip those here.
    samples = []
    for seed in range(256):
        rng = np.random.default_rng(seed)
        genes = rng.normal(0, .5, (N, 6))
        for gen in range(1, 101):
            if gen % 25 == 0:
                samples.append(quiz(genes))
            genes = offspring(rng, genes, None, True)
    shares = np.mean(samples, axis=0)
    check('3 neutral shares', shares, np.all(abs(shares-.5) <= .05))
    job = ('patchy', 'selection', 42, (25,))
    same = simulate(job) == simulate(job)
    check('4 reproducible', same, same)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--pilot', action='store_true')
    mode.add_argument('--full', action='store_true')
    args = parser.parse_args()
    checks()
    if args.pilot or args.full:
        lengths = (100,)*3 if args.pilot else (1500, 1500, 500)
        seeds = 2 if args.pilot else 10
        jobs = list(product(POLICE, CONTROLS, range(seeds), [lengths]))
        path = Path(__file__).resolve().parent.parent / 'results' / 'simple.csv'
        path.parent.mkdir(exist_ok=True)
        start = perf_counter()
        with ProcessPoolExecutor(9) as pool, path.open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(HEADER.split(','))
            for rows in pool.map(simulate, jobs):
                writer.writerows(rows)
                f.flush()
        elapsed = perf_counter() - start
        speed = len(jobs)*sum(lengths)/elapsed
        print(f'{elapsed:.2f}s, {speed:.3f} generations/s, full {315000/speed/3600:.2f}h')
