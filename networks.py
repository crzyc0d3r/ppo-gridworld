"""Tiny numpy neural-network layer stack with manual backprop and Adam.

No autograd framework: the gradients PPO needs are simple enough to write
by hand, which also makes it obvious where each term of the loss flows.
"""

import numpy as np


class Adam:
    """Standard Adam optimizer over a dict of parameter arrays."""

    def __init__(self, params, lr=3e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for k in params:
            g = grads[k]
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * g * g
            m_hat = self.m[k] / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1.0 - self.beta2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class MLP:
    """One-hidden-layer perceptron: x -> tanh(x W1 + b1) W2 + b2."""

    def __init__(self, in_dim, hidden_dim, out_dim, seed=0, out_scale=0.01):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0.0, np.sqrt(2.0 / in_dim), (in_dim, hidden_dim)),
            "b1": np.zeros(hidden_dim),
            # Small output init keeps the initial policy near-uniform.
            "W2": rng.normal(0.0, np.sqrt(2.0 / hidden_dim), (hidden_dim, out_dim)) * out_scale,
            "b2": np.zeros(out_dim),
        }

    def forward(self, x):
        """x: (N, in_dim). Returns (out, cache) with out: (N, out_dim)."""
        h = np.tanh(x @ self.params["W1"] + self.params["b1"])
        out = h @ self.params["W2"] + self.params["b2"]
        return out, (x, h)

    def backward(self, cache, dout):
        """dout: gradient of the loss w.r.t. the network output."""
        x, h = cache
        grads = {
            "W2": h.T @ dout,
            "b2": dout.sum(axis=0),
        }
        dh = dout @ self.params["W2"].T
        dz1 = dh * (1.0 - h * h)  # tanh'
        grads["W1"] = x.T @ dz1
        grads["b1"] = dz1.sum(axis=0)
        return grads


def softmax(logits):
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def log_softmax(logits):
    z = logits - logits.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
