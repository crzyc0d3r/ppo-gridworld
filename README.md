# Proximal policy optimization in a gridworld

Train a Proximal Policy Optimization (PPO) agent in a stochastic
gridworld using NumPy. Follow its return, evaluation success rate and
learned policy on the CPU.

## Why

PPO is the reference point for modern policy optimization: RLHF pipelines for large language models were originally built on it, and later methods (DPO, GRPO, constitutional-style reward shaping) are best understood as reactions to PPO's design. The core ideas are small enough to fit in a few hundred readable lines:

- **The problem**: naive policy-gradient steps can be arbitrarily large. One bad update can wreck a policy in a way it never recovers from, because the next batch of data is collected *by the broken policy*.
- **The fix.** PPO uses a **clipped surrogate objective** with probability ratio $`r=\pi_{\mathrm{new}}(a\mid s)/\pi_{\mathrm{old}}(a\mid s)`$. For positive advantage, the objective stops increasing above $`1+\epsilon`$. For negative advantage, it stops increasing below $`1-\epsilon`$. Only the flat branch has zero gradient with respect to $`r`$ for a nonzero advantage.
- **Supporting cast**: an actor-critic setup, **Generalized Advantage Estimation (GAE)** to trade bias against variance, an entropy bonus for exploration, and **approx-KL early stopping** as a second safety net.

Everything here, including backprop and Adam, is written by hand so each term of the loss is visible. The training log prints the diagnostics practitioners actually watch for unhealthy runs: approximate KL, clip fraction, entropy, and the critic's explained variance.

## Code map

| File | Responsibility |
|---|---|
| `env.py` | Inline 5x5 slippery gridworld: one-hot observations, 4 actions, pits, goal, step penalty, time limit, ASCII policy renderer. |
| `networks.py` | Minimal numpy building blocks: one-hidden-layer MLP with manual backprop, Adam optimizer, stable softmax / log-softmax. |
| `ppo.py` | The algorithm: rollout buffer, GAE, clipped surrogate gradient (zeroed on the clipped branch), entropy bonus, value-function MSE, KL early stopping, diagnostics. |
| `train.py` | Training loop: collect rollouts, update, log diagnostics, greedy evaluation, ASCII policy map, optional learning-curve plot. |
| `requirements.txt` | numpy + matplotlib (matplotlib only used with `--plot`). |

## Architecture

![Proximal policy optimization in a gridworld · Architecture and data flow](docs/architecture.svg)

## Run

```bash
pip install -r requirements.txt
python train.py                 # ~60 updates, prints diagnostics table
python train.py --plot          # also saves learning_curve.png
python train.py --updates 100 --steps 4096 --seed 7
```

Expected outcome: mean episode return climbs from around `-1` to roughly `+0.6`, greedy evaluation reaches the goal in ~95%+ of episodes (the slippery floor introduces randomness), and the printed ASCII policy routes around the pits.

## Reading the diagnostics

| Signal | Healthy | Unhealthy |
|---|---|---|
| approx KL | small, near the target (0.02) | spikes — policy jumping too far per update |
| clip fraction | a few percent | very high — ratios constantly leaving the trust region |
| entropy | decays gradually | collapses to ~0 early — premature determinism |
| explained variance | trends toward 1 | near 0 or negative — critic not learning, GAE is noise |

## Related reading

- PPO paper: [Proximal Policy Optimization Algorithms (Schulman et al., 2017)](https://arxiv.org/abs/1707.06347)
- GAE paper: [High-Dimensional Continuous Control Using GAE (Schulman et al., 2015)](https://arxiv.org/abs/1506.02438)
- A widely used reference implementation: [CleanRL](https://github.com/vwxyzjn/cleanrl)
- Implementation details matter in PPO: [The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)
