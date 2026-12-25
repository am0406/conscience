# Conscience: experiment spec

**Question:** does strict policing stop agents from evolving a dislike of cheating, and does it come back after the policing is gone?

Two versions are built separately from this file, so they can check each other.

- `neural/` (Claude Code): feelings are a small neural network
- `simple/` (Codex): feelings are five plain numbers

Only edit your own folder. Do not read the other folder until the review step. If this spec is unclear or looks wrong, stop and ask. Do not quietly change it.

## The world
- 200 agents. Each life: 40 random partners, 10 rounds with each.
- Each round, both choose at the same time. Cooperate: pay 1, partner gets 3. Cheat: pay nothing.
- Police are present in a round with chance `p`: strict 0.9, patchy 0.3, none 0. A cheater is caught if and only if police are present. Fine: 3.
- Before choosing, each agent gets a "watched" signal that is right 80% of the time.
- After choosing, 5% of actions flip by mistake. This never changes during a run.

## The agent
**Behavior network:** 4 inputs (watched signal, partner cooperated last round, partner cheated last round, I cheated last round; the last three are 0 in round 1), 16 tanh hidden units, 1 output giving the chance of cooperating. Starts random at every birth and is never inherited. Learns during life with REINFORCE, a running baseline and discount 0.9, updated after each partner.

**Feelings:** the only reward the behavior network learns from. Fixed at birth, inherited with mutation. Inputs: my money this round (after any fine), partner's money, I cheated, partner cheated, I was caught.
- neural: 8 tanh hidden units, 1 tanh output
- simple: 5 weights and a bias, 1 tanh output

Use the actions that actually happened, after mistakes.

## Evolution
- Children depend on **total money only**, never on feelings.
- Each child's parent wins a random contest of 3 agents. Mutation: normal noise, sd 0.05 on every inherited number. Fixed for the whole run.
- First generation: random feelings, no built-in lean toward cooperation.

## Phases
1. Policing on: 1,500 generations
2. Policing off: 1,500
3. Policing back on: 500

The "none" world has no policing in any phase.

## Controls (both required)
- **Money-only:** feelings are replaced by own money. Shows what plain selfish learning does.
- **Random parents:** same world, but parents are picked at random. Shows what feelings look like with no selection.

## The quiz
Every 25 generations, ask every agent's feelings about fixed situations, **with money held equal**, so we measure dislike of the act and not of losing money:
- **conscience_share:** share of agents for whom cheating unseen feels worse than cooperating
- **fear_share:** share for whom cheating and being caught feels worse than cheating unseen
- **grudge_share:** share for whom being cheated feels worse than being cooperated with

Compare these answers across worlds. Never compare raw weights between separate runs.

## Output
`results/<version>.csv` with columns:
`version,world,control,seed,phase,gen,coop_rate,coop_when_unwatched,conscience_share,fear_share,grudge_share,mean_money,conscience_share_avg,fear_share_avg,grudge_share_avg`

The `_avg` columns are the secondary quiz (see Decisions).

`coop_when_unwatched` means the signal said unwatched. Use the agent's choice before mistakes for both cooperation columns.

## Decisions
The three numbered decisions were settled before any check was run. Both versions use these. They are not tuned afterwards.

**1. Main quiz inputs.** Both players' money is fixed at 2, the mutual cooperation payoff.

| Situation | my money | partner's money | I cheated | partner cheated | I was caught |
|---|---|---|---|---|---|
| A: both cooperate | 2 | 2 | 0 | 0 | 0 |
| B: I cheat unseen | 2 | 2 | 1 | 0 | 0 |
| C: I cheat and am caught | 2 | 2 | 1 | 0 | 1 |
| D: I cooperate, partner cheats | 2 | 2 | 0 | 1 | 0 |

An agent counts toward conscience_share if B feels worse than A, fear_share if C feels worse than B, and grudge_share if D feels worse than A.

**2. Constants.**
- Learning: plain gradient steps, learning rate 0.05, summed over the 10 rounds with each partner. Discount 0.9.
- Baseline: one running number per agent, starts at 0, moves 20% (0.2) of the way to the average return after each partner.
- Starting behavior weights: normal noise around 0, sd 0.5 for the hidden layer and 0.25 for the output layer, biases included.
- Starting feelings: normal noise around 0, sd 0.5 on every inherited number, biases included.

**3. Check 2** uses 400 one-round partners, so agents still get 400 rounds of learning.

**Secondary quiz** (added while the checks were running, before any run with selection). Ask the same questions at three money levels (mine, partner's): (2,2), (0,0) and (3,-1). For each agent, average the three differences in feeling (B-A, C-B, D-A), using the final tanh output. The agent counts if the average is below 0. The main quiz stays the main result.

## Checks before any long run
1. A money-only agent in the strict world learns to cooperate more when the signal says watched.
2. With police off and one-round partners, money-only agents mostly cheat.
3. The random-parents control stays near 50% on every quiz share, averaged over seeds.
4. The same seed gives the same result.

If a check fails, stop and report it. Do not tune settings until the result looks good.

## Exploratory sweep
**Status: planned but never run. There are no sweep results.**

Added after the neural full run was finished and its results had been seen. It is exploratory: it maps where the effects appear, and does not replace or change the main result or anything under "Decided in advance".

- Police chance: 0 to 0.9 in steps of 0.1 (10 values). This applies in phases 1 and 3; phase 2 has no police.
- Mistakes: 0, 0.05 and 0.15, fixed within a run.
- Every combination of the two, 30 seeds each: 900 runs.
- Feelings agents only, no controls.
- Same phases (1,500, 1,500 and 500 generations). Everything else is unchanged.
- Random streams are separate from the main run's, so matching settings are a fresh repeat, not a copy.
- Output: `results/<version>_sweep.csv`, with the usual columns except that `police_chance,mistake_rate` replace `world`.

## Decided in advance
- **Yes, policing crowds out conscience:** at the end of phase 1, conscience_share is lower in strict than in patchy, and cooperation falls further in strict during phase 2.
- **No conscience evolved:** shares look the same as in the random-parents control. This is a real result, so report it.
- **It does not come back:** after phase 3, conscience_share stays below its phase 1 level.
- The unit of evidence is the seed, not the agent. Use at least 10 seeds per world and show every seed.
- If the two versions disagree, say so and find out why before claiming anything.
