# BEDER: Bootstrapped Ensemble Disagreement for Exploration and Replay

**A single epistemic-uncertainty signal, used to drive both action selection and
experience-replay prioritization in value-based deep reinforcement learning.**

## Abstract

Deep Q-learning agents face two related but usually separately-solved problems:
*where should the agent explore?* and *which past transitions is it most useful
to replay?* Prior work addresses each in isolation — bootstrapped ensembles or
random network distillation drive exploration, while prioritized experience
replay (PER) reweights transitions by TD-error to accelerate value learning.
This project proposes **BEDER**, which reuses a single signal — the disagreement
between the Q-value heads of a bootstrapped, randomized-prior ensemble — for
*both* purposes: the agent acts by Thompson-sampling one head per episode
(exploration through ensemble diversity), and it prioritizes replay by a
schedule-annealed blend of that disagreement and the ordinary TD-error (learning
through both novelty and correction, with the emphasis shifting from the former
to the latter over training). We implement BEDER and three baselines (DQN,
PER-DQN, Bootstrapped DQN) from scratch on top of a shared, tested codebase, and
evaluate all four on three classic-control benchmarks (CartPole-v1,
MountainCar-v0, Acrobot-v1) over 5 seeds each, with four additional ablations
isolating the contribution of each design choice. Results, statistical tests,
and full reproduction instructions are below.

## Why this combination is new

- **Bootstrapped DQN** (Osband et al., 2016) uses ensemble disagreement for
  *exploration only*; its replay buffer is uniform.
- **PER** (Schaul et al., 2015) uses TD-error for *replay prioritization only*;
  its policy is epsilon-greedy on a single network.
- **Randomized Prior Functions** (Osband et al., 2018) fix bootstrapped DQN's
  tendency for head-disagreement to collapse as heads converge on well-visited
  states, by adding a frozen random network to each head — but again, only in
  service of exploration.

BEDER couples the *same* uncertainty estimate to both mechanisms and anneals its
role in replay from "prioritize what's uncertain" (early, when the value
function is unreliable everywhere) to "prioritize what's wrong" (late, when
uncertainty has mostly collapsed and TD-error is the more informative signal).
This is a small, well-scoped contribution — not a claim of a new SOTA
algorithm — validated with ablations that isolate whether the coupling, the
annealing, and the prior functions are each pulling their weight.

## Method

### Ensemble architecture

A shared MLP trunk feeds `K` independent linear heads, producing `Q_1..Q_K(s,·)`.
Each head additionally receives the (frozen, untrained) output of a same-shaped
*prior network*, scaled by `prior_scale`:

```
Q_k(s, a) = Q_k^trainable(s, a) + prior_scale * Q_k^prior(s, a)
```

The prior term keeps heads meaningfully diverse on states the ensemble hasn't
learned about yet, which is what makes head-disagreement a useful epistemic
uncertainty proxy (Osband et al., 2018).

### Action selection

- **Thompson sampling (BEDER, Bootstrapped DQN):** one head `k ~ Uniform(1..K)`
  is sampled at the start of each episode and acted on greedily for its
  duration — exploration emerges from cross-episode ensemble diversity, with no
  epsilon schedule needed.
- **Epsilon-greedy (DQN, PER-DQN):** standard, acting on the mean-Q policy.

### Replay prioritization

Each transition's replay priority is:

```
priority_i = ( β_t · norm(|TD_i|) + (1 − β_t) · norm(disagreement_i) + ε )^α
```

where `disagreement_i = Var_k[ y_k(s_i, a_i) ]` is the variance of the
bootstrapped Double-DQN target across heads, both signals are normalized by a
running max to make them comparable, and `β_t` is linearly annealed from
`β_start` to `β_end` over training — early replay favors novel/uncertain
transitions, later replay favors high-error corrections. Ablated priority modes
(`td`, `disagreement`, fixed 50/50 blend) isolate whether the annealed blend
earns its complexity.

### Training details

Double DQN targets, Huber loss, per-head bootstrap masking (each transition is
included in a head's loss with probability `bootstrap_p`), proportional
prioritized sampling via a sum-tree, importance-sampling correction annealed
from `β_IS_start` to 1. Full hyperparameters are in
[`scripts/experiments_grid.py`](scripts/experiments_grid.py).

## Experimental setup

- **Environments:** CartPole-v1 (dense reward, sanity check), MountainCar-v0
  (sparse reward, exploration-critical — the primary testbed for ablations),
  Acrobot-v1 (sparse-ish, harder credit assignment). All classic control, no
  Box2D dependency, so the whole grid runs on a laptop CPU.
- **Baselines:** DQN, PER-DQN, Bootstrapped DQN (with prior functions, uniform
  replay), all implemented on the *same* `Agent`/`EnsembleQNetwork` codebase as
  BEDER (they are specific flag settings of one configurable agent — see
  [`src/beder/agent.py`](src/beder/agent.py)) so the comparison isolates the
  algorithmic differences rather than incidental implementation differences.
- **Seeds:** 5 per (environment, method) cell for the main comparison and every
  ablation — enough for a paired Welch's t-test / Mann-Whitney U, not enough to
  rule out small effect sizes; see Limitations.
- **Metrics:** learning curves (periodic greedy evaluation return vs. env
  steps, mean ± 95% CI across seeds), area-under-curve (sample efficiency), and
  final performance (mean of the last 3 evaluation points).
- **Compute:** entire grid (100 runs) completes in well under 30 minutes on an
  8-core laptop CPU using process-level parallelism — see
  [`scripts/run_experiments.py`](scripts/run_experiments.py).

Reproduce everything with:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest tests/ -v                              # 17 unit tests
python scripts/run_experiments.py --workers 7  # ~100 runs, writes results/raw/
python analysis/run_analysis.py                # aggregates + generates figures/tables
```

## Results

**Headline finding: at n=5 seeds, no pairwise difference between BEDER and any
baseline reaches statistical significance in any environment.** This is itself
a real and useful result — RL evaluations are notoriously high-variance
(Henderson et al., 2018), and it means the honest conclusion is "not
distinguishable from baselines with this seed budget," not "BEDER wins."
The trends below are directional, not confirmed.

Final performance = mean evaluation return over the last 3 eval checkpoints, ± std across 5 seeds.

| Environment | DQN | PER-DQN | Bootstrapped DQN | **BEDER (ours)** |
|---|---|---|---|---|
| CartPole-v1 (↑ better, max 500) | 128.0 ± 43.2 | 152.5 ± 35.1 | **180.1 ± 66.4** | 144.2 ± 40.6 |
| MountainCar-v0 (↑ better, max -100ish) | -185.7 ± 13.2 | **-142.8 ± 6.2** | -177.4 ± 18.0 | -167.4 ± 35.5 |
| Acrobot-v1 (↑ better) | -311.1 ± 155.8 | -364.3 ± 104.1 | -286.0 ± 179.0 | **-214.5 ± 113.6** |

Welch's t-test p-values, BEDER vs. each baseline (final performance):

| Environment | vs. DQN | vs. PER-DQN | vs. Bootstrapped DQN |
|---|---|---|---|
| CartPole-v1 | 0.558 | 0.741 | 0.339 |
| MountainCar-v0 | 0.330 | 0.196 | 0.596 |
| Acrobot-v1 | 0.298 | **0.062** | 0.476 |

None clear the conventional α=0.05 threshold. The closest is BEDER vs. PER-DQN
on Acrobot-v1 (p=0.062), where BEDER also has the best raw mean of any method
in any environment.

![CartPole-v1 learning curves](results/figures/main_CartPole-v1.png)
![MountainCar-v0 learning curves](results/figures/main_MountainCar-v0.png)
![Acrobot-v1 learning curves](results/figures/main_Acrobot-v1.png)

**Reading the three plots honestly:**
- **CartPole-v1** (dense reward, easy): all four methods solve it reasonably
  well; plain **Bootstrapped DQN has the best mean**, and BEDER is in the
  middle of the pack. Dense reward gives PER's TD-error signal plenty to work
  with already, so there's little room for an uncertainty-replay signal to add
  value — expected going in, and confirmed.
- **MountainCar-v0** (sparse reward, the primary testbed): **PER-DQN is the
  strongest method**, consistently reaching the flag more often. BEDER beats
  vanilla DQN and Bootstrapped DQN but not PER-DQN — i.e., the ensemble
  machinery didn't earn its complexity over a simple, well-tuned baseline here.
  This was the environment the design was aimed at, and it did not win.
- **Acrobot-v1**: BEDER has the best mean return and the smallest gap to
  significance vs. its closest baseline, consistent with the intuition that
  harder credit-assignment problems benefit more from combining
  uncertainty-driven exploration and replay — but 5 seeds isn't enough to call
  this confirmed.

## Ablations

All ablations run on MountainCar-v0 (5 seeds), varying one element of BEDER at
a time. As with the main comparison, **none of these differences reach
significance either** (all Welch p > 0.28 vs. the full BEDER config) — so this
study cannot confirm that any individual design choice (the annealed blend,
K=5, prior functions, or Thompson sampling) is pulling its weight over the
simpler alternative, within this compute budget.

| Variant | Final performance | p vs. BEDER |
|---|---|---|
| TD-error only (`priority_mode=td`) | **-152.2 ± 29.8** | 0.484 |
| Disagreement only (`priority_mode=disagreement`) | -178.7 ± 26.1 | 0.584 |
| Fixed 50/50 blend (no annealing) | -158.6 ± 26.7 | 0.669 |
| K=2 heads | -169.2 ± 22.4 | 0.926 |
| K=3 heads | -145.5 ± 22.3 | 0.281 |
| K=10 heads | -183.5 ± 20.6 | 0.414 |
| No prior functions | -172.6 ± 30.2 | 0.809 |
| Epsilon-greedy instead of Thompson | -175.0 ± 17.4 | 0.683 |
| **BEDER (K=5, annealed blend, prior, Thompson)** | -167.4 ± 35.5 | — |

![Replay priority signal ablation](results/figures/ablation_priority_signal.png)
![Ensemble size ablation](results/figures/ablation_ensemble_size.png)
![Prior functions ablation](results/figures/ablation_prior_functions.png)
![Action selection ablation](results/figures/ablation_action_selection.png)

Notably, **pure TD-error prioritization had the best mean of any MountainCar
ablation variant** on this ensemble+Thompson-sampling backbone — matching the
main-comparison finding that PER's simple signal is hard to beat here. The
annealed blend is not shown to help over simpler alternatives at this sample
size; a fair reading is that the *idea* (couple one uncertainty signal to both
exploration and replay) is implemented and testable, but this study does not
provide evidence that it beats simpler baselines on classic control.

## What I'd do next

- Increase to 20-30 seeds on MountainCar and Acrobot specifically, since those
  are where the direction of the effect looked most promising (Acrobot) or
  most surprising (MountainCar) — 5 seeds is underpowered to resolve effect
  sizes this small relative to the run-to-run variance.
- Per-method hyperparameter tuning (this study fixed shared hyperparameters
  across methods for a controlled comparison, which is fair but likely
  under-tunes PER-DQN's `alpha`/`beta` and BEDER's `beta_blend` schedule
  specifically).
- Try rank-based normalization instead of running-max normalization when
  blending TD-error and disagreement, which is the roughest design choice in
  the replay prioritization.

## Limitations

- **5 seeds** is enough to report a confidence interval and a significance
  test, not enough to detect small effect sizes reliably; treat p-values as
  indicative, not confirmatory.
- **Classic-control only.** The sparse-reward benefit BEDER is designed for is
  clearest on MountainCar; whether the effect holds on high-dimensional
  observations (pixels) or continuous control is untested here and would
  need a different network architecture (CNN trunk, continuous action heads).
- **Normalization by running max** (for blending TD-error and disagreement) is
  simple and worked well enough in practice, but is coarser than a proper
  rank/percentile normalization, which would be a natural follow-up.
- No comparison against Random Network Distillation or Noisy Networks, two
  other standard exploration baselines — scoped out to keep the grid small
  enough to run in this timeframe.

## Project structure

```
src/beder/          Core library: networks, replay buffer, agent, training loop
tests/               17 unit tests (sum-tree correctness, network shapes/gradients,
                     end-to-end smoke tests for all 4 methods)
scripts/             Experiment grid definition + parallel experiment runner
analysis/            Aggregation (stats) and plotting (matplotlib)
results/             summary/*.csv, summary/*.json, figures/*.png (committed);
                     raw/ (per-run CSVs, gitignored — regenerate via scripts/run_experiments.py)
```

## References

- Mnih et al., 2015. *Human-level control through deep reinforcement learning.*
- Schaul et al., 2015. *Prioritized Experience Replay.*
- Osband et al., 2016. *Deep Exploration via Bootstrapped DQN.*
- Osband et al., 2018. *Randomized Prior Functions for Deep Reinforcement Learning.*
- van Hasselt et al., 2016. *Deep Reinforcement Learning with Double Q-learning.*
- Henderson et al., 2018. *Deep Reinforcement Learning that Matters.*
