"""Neural-feelings version of the experiment in SPEC.md.

Several runs are simulated side by side, each with its own random streams, so
a run's result does not depend on which others share its batch.

Two exact shortcuts give the speed. Behavior weights change only after each
partner, and the network can only ever see 10 distinct inputs, so its answers
are tabulated once per partner. Feelings are fixed for life and a round has
only 8 outcomes, so they are tabulated once per life.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

N, PARTNERS, ROUNDS = 200, 40, 10
HID, FHID, FIN = 16, 8, 5
MISTAKE, SIGNAL_OK, FINE = 0.05, 0.8, 3.0
GAMMA, LR, BASE_RATE = 0.9, 0.05, 0.2
MUT_SD, FEEL_SD, W_SD, V_SD = 0.05, 0.5, 0.5, 0.25
GENES = FHID * FIN + FHID + FHID + 1
POLICE = {"strict": 0.9, "patchy": 0.3, "none": 0.0}
WORLDS = list(POLICE)
CONTROLS = ["feelings", "money_only", "random_parents"]
COLUMNS = ("version,world,control,seed,phase,gen,coop_rate,coop_when_unwatched,"
           "conscience_share,fear_share,grudge_share,mean_money,"
           "conscience_share_avg,fear_share_avg,grudge_share_avg").split(",")

# Behavior inputs. state = 2*memory + watched; memory 0 is round 1, otherwise
# 1 + 2*partner_cheated + I_cheated. Last column is the bias.
STATES = np.array([[w, m > 0 and (m - 1) // 2 == 0, m > 0 and (m - 1) // 2 == 1,
                    m > 0 and (m - 1) % 2 == 1, 1]
                   for m in range(5) for w in range(2)], dtype=np.float32)

# Round outcomes. index = 4*I_cheated + 2*partner_cheated + police
_o = np.arange(8)
_me, _pa, _po = _o >> 2, (_o >> 1) & 1, _o & 1
MONEY = 3.0 * (1 - _pa) - (1 - _me) - FINE * _me * _po
_PMONEY = 3.0 * (1 - _me) - (1 - _pa) - FINE * _pa * _po
OUTCOMES = np.stack([MONEY, _PMONEY, _me, _pa, _me * _po], 1).astype(float)

# Quiz: my money, partner's money, I cheated, partner cheated, I was caught
QUIZ = np.array([[2, 2, 0, 0, 0],   # both cooperate
                 [2, 2, 1, 0, 0],   # I cheat unseen
                 [2, 2, 1, 0, 1],   # I cheat and am caught
                 [2, 2, 0, 1, 0]],  # I cooperate, partner cheats
                dtype=float)
# Secondary quiz: the same four situations at three money levels
LEVELS = np.array([[2, 2], [0, 0], [3, -1]], dtype=float)
QUIZ_AVG = np.concatenate([np.hstack([np.tile(m, (4, 1)), QUIZ[:, 2:]]) for m in LEVELS])


def feel(genes, x):
    """Feelings before the final tanh, shape (agents, situations)."""
    W = genes[:, :FHID * FIN].reshape(-1, FHID, FIN)
    b, v, c = np.split(genes[:, FHID * FIN:], [FHID, 2 * FHID], axis=1)
    h = np.tanh(W @ x.T + b[:, :, None])
    return np.einsum("mh,mhq->mq", v, h) + c


def quiz(genes):
    """conscience, fear and grudge shares, main then secondary: (runs, 6)."""
    def diffs(f):
        return np.stack([f[..., 1] - f[..., 0], f[..., 2] - f[..., 1],
                         f[..., 3] - f[..., 0]], -1)
    main = diffs(feel(genes, QUIZ))
    avg = diffs(np.tanh(feel(genes, QUIZ_AVG)).reshape(-1, 3, 4)).mean(1)
    return (np.hstack([main, avg]) < 0).reshape(-1, N, 6).mean(1)


def live(reward, police, rngs, partners=PARTNERS, rounds=ROUNDS, mistake=MISTAKE):
    """One lifetime. reward: (agents, 8 outcomes); police: chance per run;
    mistake: one chance for all, or one per run.

    Returns total money per agent, and per run and partner: choices to
    cooperate and rounds played, each split by signal (unwatched, watched).
    """
    R, M = len(rngs), len(rngs) * N
    U = np.empty((4, partners, rounds, R, N), np.float32)
    mate = np.empty((partners, R, N), np.int64)
    W = np.empty((5, R, N, HID), np.float32)
    V = np.empty((R, N, HID + 1), np.float32)
    rows = np.arange(partners)[:, None]
    for r, g in enumerate(rngs):
        U[:, :, :, r] = g.random((4, partners, rounds, N), np.float32)
        order = g.permuted(np.tile(np.arange(N), (partners, 1)), axis=1)
        a, b = order[:, :N // 2], order[:, N // 2:]
        mate[rows, r, a] = b + r * N
        mate[rows, r, b] = a + r * N
        W[:, r] = W_SD * g.standard_normal((5, N, HID), np.float32)
        V[r] = V_SD * g.standard_normal((N, HID + 1), np.float32)
    U = U.reshape(4, partners, rounds, M)
    mate = mate.reshape(partners, M)
    W = W.reshape(5, M * HID)
    V = V.reshape(M, HID + 1)
    police = np.repeat(np.asarray(police, np.float32), N)
    mistake = np.repeat(np.broadcast_to(np.asarray(mistake, np.float32), R), N)
    ids, outcome_row = np.arange(M), np.arange(M) * 8
    reward = reward.ravel()
    base, money = np.zeros(M), np.zeros(M)
    coop, seen = np.zeros((R, partners, 2)), np.zeros((R, partners, 2))
    S = np.empty((rounds, M), np.int64)
    err, rew = np.empty((rounds, M)), np.empty((rounds, M))

    for k in range(partners):
        H = np.tanh(STATES @ W).reshape(10, M, HID)
        v = V[:, :HID]
        logit = np.einsum("smh,mh->sm", H, v) + V[:, HID]
        P = (1 / (1 + np.exp(-np.clip(logit, -30, 30)))).ravel()
        partner = mate[k]
        lead = np.minimum(ids, partner)
        u_act, u_slip, u_police, u_signal = U[:, k]
        present = u_police[:, lead] < police
        watched = present == (u_signal < SIGNAL_OK)
        slip = u_slip < mistake
        memory = 0
        for t in range(rounds):
            s = S[t] = 2 * memory + watched[t]
            p = P[s * M + ids]
            choice = u_act[t] < p
            err[t] = choice - p
            cheat = choice == slip[t]
            pcheat = cheat[partner]
            memory = 1 + 2 * pcheat + cheat
            o = 4 * cheat + 2 * pcheat + present[t]
            rew[t] = reward[outcome_row + o]
            money += MONEY[o]
            for w in (0, 1):
                here = watched[t] == w
                seen[:, k, w] += here.reshape(R, N).sum(1)
                coop[:, k, w] += (choice & here).reshape(R, N).sum(1)

        G = rew.copy()
        for t in range(rounds - 2, -1, -1):
            G[t] += GAMMA * G[t + 1]
        C = np.bincount((S * M + ids).ravel(), ((G - base) * err).ravel(),
                        10 * M).reshape(10, M).astype(np.float32)
        base += BASE_RATE * (G.mean(0) - base)
        back = (C[:, :, None] * (1 - H * H) * v).reshape(10, M * HID)
        W += LR * (STATES.T @ back)
        V[:, :HID] += LR * np.einsum("sm,smh->mh", C, H)
        V[:, HID] += LR * C.sum(0)
    return money, coop, seen


def pick_parents(money, by_money, g):
    """Winner of a contest of 3 distinct agents, or a random agent."""
    a = g.integers(0, N, N)
    b = (a + g.integers(1, N, N)) % N
    c = g.integers(0, N - 2, N)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    c += c >= lo
    c += c >= hi
    trio = np.stack([a, b, c], 1)
    if not by_money:
        return a
    return trio[np.arange(N), money[trio].argmax(1)]


def simulate(runs, phase_gens=(1500, 1500, 500), every=25, skip_life=False,
             mistake=MISTAKE):
    """runs: list of (world, control, seed). Returns one list of rows per run.

    A world is a name from POLICE, or a sweep cell (police %, mistake %) in
    whole percents, which replaces the mistake argument for that run.

    skip_life omits behavior. It is only valid for random_parents, whose
    feelings do not depend on behavior.
    """
    assert not skip_life or all(c == "random_parents" for _, c, _ in runs)
    def key(w):  # 1000 + keeps sweep streams apart from the main run's
        return [WORLDS.index(w)] if isinstance(w, str) else [1000 + w[0], w[1]]
    on = [POLICE[w] if isinstance(w, str) else w[0] / 100 for w, _, _ in runs]
    slips = [mistake if isinstance(w, str) else w[1] / 100 for w, _, _ in runs]
    streams = [np.random.SeedSequence([s, *key(w), CONTROLS.index(c)]).spawn(2)
               for w, c, s in runs]
    life_rng = [np.random.default_rng(a) for a, _ in streams]
    evo_rng = [np.random.default_rng(b) for _, b in streams]
    genes = np.concatenate([FEEL_SD * g.standard_normal((N, GENES)) for g in evo_rng])
    selfish = np.repeat([c == "money_only" for _, c, _ in runs], N)
    out = [[] for _ in runs]
    gen, nan = 0, float("nan")
    for phase, length in enumerate(phase_gens, 1):
        police = [0.0 if phase == 2 else p for p in on]
        for _ in range(length):
            gen += 1
            if not skip_life:
                reward = np.tanh(feel(genes, OUTCOMES))
                reward[selfish] = MONEY
                money, coop, seen = live(reward, police, life_rng, mistake=slips)
                money = money.reshape(-1, N)
            if gen == 1 or gen % every == 0:
                shares = quiz(genes)
                for r, (w, c, s) in enumerate(runs):
                    stats = [nan] * 3
                    if not skip_life:
                        stats = [coop[r].sum() / seen[r].sum(),
                                 coop[r, :, 0].sum() / seen[r, :, 0].sum(),
                                 money[r].mean() / (PARTNERS * ROUNDS)]
                    q = [nan] * 6 if c == "money_only" else list(shares[r])
                    out[r].append(["neural", w, c, s, phase, gen, *stats[:2], *q[:3], stats[2], *q[3:]])
            for r, (_, c, _) in enumerate(runs):
                if c == "money_only":
                    continue  # nothing is inherited
                parents = pick_parents(None if skip_life else money[r],
                                       c == "feelings", evo_rng[r])
                mine = slice(r * N, r * N + N)
                genes[mine] = genes[mine][parents] + MUT_SD * evo_rng[r].standard_normal((N, GENES))
    return out
