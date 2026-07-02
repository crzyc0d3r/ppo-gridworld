"""Train PPO on the slippery gridworld and print health diagnostics.

Usage:
    python train.py [--updates 60] [--steps 2048] [--seed 0] [--plot]
"""

import argparse

import numpy as np

from env import GridWorld
from ppo import PPOAgent, RolloutBuffer


def collect_rollout(env, agent, n_steps, obs):
    """Gather ``n_steps`` on-policy transitions; returns (buffer, next obs, episode returns)."""
    buf = RolloutBuffer()
    ep_returns = []
    ep_ret = 0.0
    for _ in range(n_steps):
        action, log_prob, value = agent.act(obs)
        obs_next, reward, terminated, truncated = env.step(action)
        done = terminated or truncated
        # Bootstrap value of the successor state: 0 for a true terminal,
        # the critic's estimate otherwise (covers truncation correctly).
        next_value = 0.0 if terminated else agent.value(obs_next)
        buf.add(obs, action, reward, value, next_value, log_prob, done)
        ep_ret += reward
        if done:
            ep_returns.append(ep_ret)
            ep_ret = 0.0
            obs = env.reset()
        else:
            obs = obs_next
    return buf, obs, ep_returns


def evaluate(agent, episodes=100, seed=1234):
    env = GridWorld(seed=seed)
    returns, successes = [], 0
    for _ in range(episodes):
        obs = env.reset()
        total = 0.0
        while True:
            obs, reward, terminated, truncated = env.step(agent.greedy_action(obs))
            total += reward
            if terminated or truncated:
                successes += int(terminated and reward > 0)
                break
        returns.append(total)
    return float(np.mean(returns)), successes / episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=60)
    parser.add_argument("--steps", type=int, default=2048, help="rollout length per update")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plot", action="store_true", help="save learning_curve.png")
    args = parser.parse_args()

    env = GridWorld(seed=args.seed)
    agent = PPOAgent(env.obs_dim, env.n_actions, seed=args.seed)

    obs = env.reset()
    history = []
    print(f"{'upd':>4} {'ep_ret':>8} {'kl':>8} {'clip%':>7} {'entropy':>8} "
          f"{'expl_var':>9} {'epochs':>6}")
    for update in range(1, args.updates + 1):
        buf, obs, ep_returns = collect_rollout(env, agent, args.steps, obs)
        stats = agent.update(buf)
        mean_ret = float(np.mean(ep_returns)) if ep_returns else float("nan")
        history.append(mean_ret)
        if update % 5 == 0 or update == 1:
            print(f"{update:>4} {mean_ret:>8.3f} {stats['approx_kl']:>8.4f} "
                  f"{stats['clip_frac'] * 100:>6.1f}% {stats['entropy']:>8.3f} "
                  f"{stats['explained_var']:>9.3f} {stats['epochs_run']:>6}")

    mean_ret, success = evaluate(agent)
    print(f"\nGreedy evaluation over 100 episodes: "
          f"mean return {mean_ret:.3f}, goal reached {success * 100:.0f}% of the time")
    print("\nLearned greedy policy (G=goal, X=pit):")
    print(env.render_policy(agent.greedy_action))

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(7, 4))
        plt.plot(history)
        plt.xlabel("update")
        plt.ylabel("mean episode return")
        plt.title("PPO on the slippery gridworld")
        plt.tight_layout()
        plt.savefig("learning_curve.png", dpi=120)
        print("\nSaved learning_curve.png")


if __name__ == "__main__":
    main()
