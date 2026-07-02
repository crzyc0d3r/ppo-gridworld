"""Proximal Policy Optimization (clipped surrogate) in plain numpy.

Implements the pieces that make PPO PPO:

* on-policy rollouts with log-prob and value bookkeeping,
* Generalized Advantage Estimation (GAE),
* the clipped surrogate objective (gradient is zeroed on the flat,
  clipped branch of the min),
* an entropy bonus,
* approximate-KL early stopping, plus the diagnostics practitioners
  watch for unhealthy runs: approx KL, clip fraction, entropy, and
  explained variance of the value function.
"""

import numpy as np

from networks import MLP, Adam, softmax, log_softmax


class RolloutBuffer:
    def __init__(self):
        self.obs = []
        self.actions = []
        self.rewards = []
        self.values = []       # V(s_t)
        self.next_values = []  # V(s_{t+1}), 0.0 when the episode truly terminated
        self.log_probs = []
        self.dones = []        # episode boundary AFTER this step (terminated or truncated)

    def add(self, obs, action, reward, value, next_value, log_prob, done):
        self.obs.append(obs)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.next_values.append(next_value)
        self.log_probs.append(log_prob)
        self.dones.append(done)

    def __len__(self):
        return len(self.obs)


def compute_gae(rewards, values, next_values, dones, gamma, lam):
    """Generalized Advantage Estimation over a flat rollout.

    ``dones[t]`` marks an episode boundary after step t; the advantage never
    flows across it. ``next_values[t]`` is the critic's bootstrap for the
    state after step t (already 0 for true terminal states, and V(s_final)
    for time-limit truncations, so both cases are handled uniformly).
    """
    n = len(rewards)
    adv = np.zeros(n)
    next_adv = 0.0
    for t in reversed(range(n)):
        carry = 0.0 if dones[t] else next_adv
        delta = rewards[t] + gamma * next_values[t] - values[t]
        adv[t] = delta + gamma * lam * carry
        next_adv = adv[t]
    returns = adv + np.asarray(values)
    return adv, returns


class PPOAgent:
    def __init__(
        self,
        obs_dim,
        n_actions,
        hidden_dim=64,
        pi_lr=3e-3,
        vf_lr=5e-3,
        gamma=0.99,
        lam=0.95,
        clip_eps=0.2,
        ent_coef=0.01,
        epochs=8,
        minibatch_size=256,
        target_kl=0.02,
        seed=0,
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.lam = lam
        self.clip_eps = clip_eps
        self.ent_coef = ent_coef
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.target_kl = target_kl
        self.rng = np.random.default_rng(seed)

        self.pi = MLP(obs_dim, hidden_dim, n_actions, seed=seed)
        self.vf = MLP(obs_dim, hidden_dim, 1, seed=seed + 1, out_scale=1.0)
        self.pi_opt = Adam(self.pi.params, lr=pi_lr)
        self.vf_opt = Adam(self.vf.params, lr=vf_lr)

    # ------------------------------------------------------------------ act
    def policy(self, obs):
        logits, _ = self.pi.forward(obs[None, :])
        return softmax(logits)[0]

    def act(self, obs):
        probs = self.policy(obs)
        action = int(self.rng.choice(self.n_actions, p=probs))
        value = float(self.vf.forward(obs[None, :])[0][0, 0])
        return action, float(np.log(probs[action] + 1e-12)), value

    def greedy_action(self, obs):
        return int(np.argmax(self.policy(obs)))

    def value(self, obs):
        return float(self.vf.forward(obs[None, :])[0][0, 0])

    # --------------------------------------------------------------- update
    def update(self, buf):
        obs = np.asarray(buf.obs)
        actions = np.asarray(buf.actions)
        old_log_probs = np.asarray(buf.log_probs)

        adv, returns = compute_gae(
            buf.rewards, buf.values, buf.next_values, buf.dones,
            self.gamma, self.lam,
        )
        adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)

        n = len(buf)
        idx = np.arange(n)
        stats = {"approx_kl": 0.0, "clip_frac": 0.0, "entropy": 0.0, "epochs_run": 0}

        for epoch in range(self.epochs):
            self.rng.shuffle(idx)
            kls, clip_fracs, entropies = [], [], []
            for start in range(0, n, self.minibatch_size):
                mb = idx[start:start + self.minibatch_size]
                kl, cf, ent = self._update_minibatch(
                    obs[mb], actions[mb], old_log_probs[mb],
                    adv_norm[mb], returns[mb],
                )
                kls.append(kl)
                clip_fracs.append(cf)
                entropies.append(ent)
            stats["approx_kl"] = float(np.mean(kls))
            stats["clip_frac"] = float(np.mean(clip_fracs))
            stats["entropy"] = float(np.mean(entropies))
            stats["epochs_run"] = epoch + 1
            # Trust-region style early stop: a large KL means the new policy
            # has drifted too far from the one that collected the data.
            if stats["approx_kl"] > 1.5 * self.target_kl:
                break

        # Explained variance: how much of the return the critic accounts for.
        var_ret = np.var(returns)
        stats["explained_var"] = float(
            1.0 - np.var(returns - np.asarray(buf.values)) / (var_ret + 1e-8)
        )
        stats["mean_return"] = float(np.mean(returns))
        return stats

    def _update_minibatch(self, obs, actions, old_log_probs, adv, returns):
        m = len(obs)
        onehot = np.zeros((m, self.n_actions))
        onehot[np.arange(m), actions] = 1.0

        # ---- policy ----
        logits, cache = self.pi.forward(obs)
        probs = softmax(logits)
        logp_all = log_softmax(logits)
        logp = logp_all[np.arange(m), actions]
        ratio = np.exp(logp - old_log_probs)

        # Which samples sit on the clipped (flat) branch of the objective?
        clipped = ((adv > 0) & (ratio > 1.0 + self.clip_eps)) | (
            (adv < 0) & (ratio < 1.0 - self.clip_eps)
        )
        active = (~clipped).astype(np.float64)

        # d/dlogits of -(ratio * A) is -(ratio * A) * (onehot - probs);
        # on the clipped branch the surrogate is constant, so gradient = 0.
        coef = -(ratio * adv * active)[:, None] / m
        dlogits = coef * (onehot - probs)

        # Entropy bonus: loss includes -ent_coef * H(pi).
        entropy = -(probs * logp_all).sum(axis=1)
        dlogits += self.ent_coef * (probs * (logp_all + entropy[:, None])) / m

        grads = self.pi.backward(cache, dlogits)
        self.pi_opt.step(self.pi.params, grads)

        # ---- value function (MSE) ----
        v, vcache = self.vf.forward(obs)
        v = v[:, 0]
        dv = (2.0 * (v - returns) / m)[:, None]
        vgrads = self.vf.backward(vcache, dv)
        self.vf_opt.step(self.vf.params, vgrads)

        approx_kl = float(np.mean(old_log_probs - logp))
        clip_frac = float(np.mean(clipped))
        return approx_kl, clip_frac, float(entropy.mean())
