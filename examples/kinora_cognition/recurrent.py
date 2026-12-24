"""Recurrent belief tracker: a GRU (NumPy, hand-written BPTT) trained to track Kinora's 8 hidden readings over a conversation.

WHY: the explicit Bayes filter (TypeScript `hypotheses.ts`) is exact only for the generative model written into it. A recurrent network
trained with a *realistic objective* can (a) approximate that filter, which tests whether the representation is learnable, and (b) in
future be trained on human-annotated conversations where no closed-form filter exists. This module implements and measures (a).

OBJECTIVES (both implemented in train_recurrent.py):
  A. cross-entropy to the TRUE latent reading of each simulated turn (what we would have with human labels);
  B. KL to the EXACT filtering posterior (distillation; gives a ceiling: the exact filter is Bayes-optimal on this simulator).

STATUS: functional and trained on a SIMULATOR (synthetic Markov chain + Gaussian turn features), NOT on human conversations. It is used
as a diagnostic comparison in the Control Centre (GRU belief vs exact filter) and is not allowed to drive behaviour.
"""
from __future__ import annotations

import json
import os

import numpy as np

H = 32
D_IN = 6
K = 8
PATH = os.path.join(os.path.dirname(__file__), "recurrent_model.npz")
META = os.path.join(os.path.dirname(__file__), "recurrent_model.json")
sig = lambda x: 1 / (1 + np.exp(-x))

# Simulator: hidden reading z_t (sticky chain), observation x_t ~ N(mu[z], sigma^2): features valence, hostility, vulnerability, laughter, question, brevity.
READINGS = ["friendly", "neutral", "venting", "vulnerable", "playful", "sarcastic", "hostile", "confused"]
MU = np.array([
    [0.7, 0.0, 0.0, 0.2, 0.2, 0.3],   # friendly
    [0.0, 0.0, 0.0, 0.0, 0.3, 0.4],   # neutral
    [-0.5, 0.1, 0.1, 0.0, 0.1, 0.2],  # venting
    [-0.4, 0.0, 0.8, 0.0, 0.1, 0.3],  # vulnerable
    [0.5, 0.0, 0.0, 0.8, 0.2, 0.3],   # playful
    [0.3, 0.3, 0.0, 0.1, 0.1, 0.2],   # sarcastic (positive words, edge)
    [-0.7, 0.9, 0.0, 0.0, 0.0, 0.5],  # hostile
    [0.0, 0.0, 0.1, 0.0, 0.9, 0.6],   # confused
])
SIGMA = 0.45
STAY = 0.55


def transition():
    T = np.full((K, K), (1 - STAY) / (K - 1))
    np.fill_diagonal(T, STAY)
    return T


def simulate(n, T=14, seed=0):
    r = np.random.default_rng(seed)
    Tm = transition()
    z = np.zeros((n, T), int)
    z[:, 0] = r.integers(0, K, n)
    for t in range(1, T):
        for i in range(n):
            z[i, t] = r.choice(K, p=Tm[z[i, t - 1]])
    x = MU[z] + r.normal(0, SIGMA, (n, T, D_IN))
    return x, z


def exact_filter(x):
    """Forward algorithm on the same generative model: the Bayes-optimal posterior for the simulator."""
    n, T, _ = x.shape
    Tm = transition()
    post = np.zeros((n, T, K))
    b = np.full((n, K), 1 / K)
    for t in range(T):
        pred = b @ Tm if t else b
        ll = -0.5 * (((x[:, t, None, :] - MU[None]) / SIGMA) ** 2).sum(-1)
        w = pred * np.exp(ll - ll.max(1, keepdims=True))
        b = w / w.sum(1, keepdims=True)
        post[:, t] = b
    return post


class GRU:
    names = ["Wz", "Uz", "bz", "Wr", "Ur", "br", "Wn", "Un", "bn", "Wo", "bo"]

    def __init__(self, seed=0):
        r = np.random.default_rng(seed)
        g = lambda a, b: r.normal(0, (1 / a) ** 0.5, (a, b))
        self.p = {"Wz": g(D_IN, H), "Uz": g(H, H), "bz": np.zeros(H), "Wr": g(D_IN, H), "Ur": g(H, H), "br": np.zeros(H), "Wn": g(D_IN, H), "Un": g(H, H), "bn": np.zeros(H), "Wo": g(H, K), "bo": np.zeros(K)}

    def forward(self, x, keep=False):
        p = self.p
        n, T, _ = x.shape
        h = np.zeros((n, H))
        logits = np.zeros((n, T, K))
        cache = []
        for t in range(T):
            xt = x[:, t]
            z = sig(xt @ p["Wz"] + h @ p["Uz"] + p["bz"])
            r = sig(xt @ p["Wr"] + h @ p["Ur"] + p["br"])
            nn = np.tanh(xt @ p["Wn"] + (r * h) @ p["Un"] + p["bn"])
            hn = (1 - z) * nn + z * h
            logits[:, t] = hn @ p["Wo"] + p["bo"]
            if keep:
                cache.append((xt, h, z, r, nn, hn))
            h = hn
        return logits, cache

    def probs(self, x):
        l, _ = self.forward(x)
        l = l - l.max(-1, keepdims=True)
        e = np.exp(l)
        return e / e.sum(-1, keepdims=True)

    def loss_grad(self, x, target):
        """target: (n,T,K) probabilities (one-hot for objective A, exact posterior for B). Loss = mean cross-entropy."""
        p = self.p
        n, T, _ = x.shape
        logits, cache = self.forward(x, keep=True)
        l = logits - logits.max(-1, keepdims=True)
        q = np.exp(l); q /= q.sum(-1, keepdims=True)
        loss = -(target * np.log(q + 1e-12)).sum(-1).mean()
        dl = (q - target) / (n * T)
        g = {k: np.zeros_like(v) for k, v in p.items()}
        dh_next = np.zeros((n, H))
        for t in reversed(range(T)):
            xt, h, z, r, nn, hn = cache[t]
            g["Wo"] += hn.T @ dl[:, t]; g["bo"] += dl[:, t].sum(0)
            dh = dl[:, t] @ p["Wo"].T + dh_next
            dn = dh * (1 - z); dz = dh * (h - nn); dhp = dh * z
            dnp = dn * (1 - nn ** 2)
            g["Wn"] += xt.T @ dnp; g["Un"] += (r * h).T @ dnp; g["bn"] += dnp.sum(0)
            drh = dnp @ p["Un"].T
            dr = drh * h; dhp += drh * r
            dzp = dz * z * (1 - z); drp = dr * r * (1 - r)
            g["Wz"] += xt.T @ dzp; g["Uz"] += h.T @ dzp; g["bz"] += dzp.sum(0)
            g["Wr"] += xt.T @ drp; g["Ur"] += h.T @ drp; g["br"] += drp.sum(0)
            dhp += dzp @ p["Uz"].T + drp @ p["Ur"].T
            dh_next = dhp
        return loss, g

    def save(self, meta):
        np.savez_compressed(PATH, **{k: v.astype(np.float32) for k, v in self.p.items()})
        json.dump(meta, open(META, "w"), indent=2, sort_keys=True)

    @staticmethod
    def load():
        if not os.path.exists(PATH):
            return None
        m = GRU()
        z = np.load(PATH)
        m.p = {k: z[k].astype(np.float64) for k in GRU.names}
        return m
