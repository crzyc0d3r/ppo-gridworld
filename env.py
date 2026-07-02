"""A small stochastic gridworld used as the PPO training environment.

The environment is deliberately tiny so the whole PPO pipeline
(rollouts, GAE, clipped updates, diagnostics) runs in seconds on a CPU.
"""

import numpy as np


class GridWorld:
    """5x5 episodic gridworld with pits and a slippery floor.

    The agent starts in the top-left corner and must reach the goal in the
    bottom-right corner while avoiding pit cells. Every move has a small
    slip probability (a random action is executed instead), which makes the
    dynamics stochastic and the value-estimation problem non-trivial.

    Observation: one-hot encoding of the agent's cell (size n_rows * n_cols).
    Actions:     0=up, 1=right, 2=down, 3=left.
    Rewards:     -0.04 per step, +1.0 at the goal, -1.0 in a pit
                 (goal and pits are terminal).
    """

    ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    ACTION_NAMES = ["^", ">", "v", "<"]

    def __init__(self, n_rows=5, n_cols=5, slip_prob=0.1, max_steps=60, seed=None):
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.slip_prob = slip_prob
        self.max_steps = max_steps
        self.goal = (n_rows - 1, n_cols - 1)
        self.pits = {(1, 3), (2, 1), (3, 3)}
        self.rng = np.random.default_rng(seed)
        self.obs_dim = n_rows * n_cols
        self.n_actions = len(self.ACTIONS)
        self.pos = (0, 0)
        self.t = 0

    def reset(self):
        self.pos = (0, 0)
        self.t = 0
        return self._obs()

    def _obs(self):
        vec = np.zeros(self.obs_dim, dtype=np.float64)
        vec[self.pos[0] * self.n_cols + self.pos[1]] = 1.0
        return vec

    def step(self, action):
        """Returns (obs, reward, terminated, truncated)."""
        self.t += 1
        if self.rng.random() < self.slip_prob:
            action = int(self.rng.integers(self.n_actions))
        dr, dc = self.ACTIONS[action]
        r = min(max(self.pos[0] + dr, 0), self.n_rows - 1)
        c = min(max(self.pos[1] + dc, 0), self.n_cols - 1)
        self.pos = (r, c)

        if self.pos == self.goal:
            return self._obs(), 1.0, True, False
        if self.pos in self.pits:
            return self._obs(), -1.0, True, False
        return self._obs(), -0.04, False, self.t >= self.max_steps

    def render_policy(self, action_fn):
        """ASCII map of the greedy action in every non-terminal cell.

        ``action_fn`` maps a one-hot observation to an action index.
        """
        lines = []
        for r in range(self.n_rows):
            row = []
            for c in range(self.n_cols):
                if (r, c) == self.goal:
                    row.append("G")
                elif (r, c) in self.pits:
                    row.append("X")
                else:
                    vec = np.zeros(self.obs_dim)
                    vec[r * self.n_cols + c] = 1.0
                    row.append(self.ACTION_NAMES[action_fn(vec)])
            lines.append(" ".join(row))
        return "\n".join(lines)
