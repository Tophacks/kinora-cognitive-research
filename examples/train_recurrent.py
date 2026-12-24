"""Train and evaluate the GRU belief tracker on the simulator. `python train_recurrent.py gradcheck` runs a finite-difference gradient check
(a numerical self-check of the hand-written BPTT, not a test suite); `python train_recurrent.py` trains both objectives and saves objective B."""
import json
import sys

import numpy as np

from kinora_cognition.recurrent import GRU, K, exact_filter, simulate


def gradcheck():
    m = GRU(1)
    x, z = simulate(4, 5, seed=3)
    tgt = np.eye(K)[z]
    loss, g = m.loss_grad(x, tgt)
    worst = 0.0
    for k in ("Wz", "Un", "bn", "Wo", "Wr"):
        a = m.p[k]
        idx = tuple(np.random.default_rng(0).integers(0, s) for s in a.shape)
        e = 1e-6
        old = a[idx]
        a[idx] = old + e; lp, _ = m.loss_grad(x, tgt)
        a[idx] = old - e; lm, _ = m.loss_grad(x, tgt)
        a[idx] = old
        num = (lp - lm) / (2 * e)
        rel = abs(num - g[k][idx]) / max(1e-8, abs(num) + abs(g[k][idx]))
        worst = max(worst, rel)
        print(k, idx, "numeric", round(num, 8), "analytic", round(float(g[k][idx]), 8), "rel", f"{rel:.2e}")
    print("worst relative error", f"{worst:.2e}", "OK" if worst < 1e-4 else "FAILED")


def fit(objective, steps=600, seed=0):
    m = GRU(seed)
    X, Z = simulate(3000, 14, seed=11)
    P = exact_filter(X)
    tgt = np.eye(K)[Z] if objective == "A" else P
    mom = {k: np.zeros_like(v) for k, v in m.p.items()}; vel = {k: np.zeros_like(v) for k, v in m.p.items()}
    rng = np.random.default_rng(5)
    for t in range(1, steps + 1):
        idx = rng.integers(0, len(X), 64)
        loss, g = m.loss_grad(X[idx], tgt[idx])
        for k in m.p:
            gk = np.clip(g[k], -1, 1)
            mom[k] = 0.9 * mom[k] + 0.1 * gk; vel[k] = 0.999 * vel[k] + 0.001 * gk * gk
            m.p[k] -= 0.01 * (mom[k] / (1 - 0.9**t)) / (np.sqrt(vel[k] / (1 - 0.999**t)) + 1e-8)
        if t % 150 == 0:
            print(objective, t, round(float(loss), 4), flush=True)
    return m


def evaluate(m):
    X, Z = simulate(1500, 14, seed=999)  # held-out simulated conversations
    P = exact_filter(X)
    Q = m.probs(X)
    acc = lambda pr: float((pr.argmax(-1) == Z).mean())
    kl = float((P * (np.log(P + 1e-12) - np.log(Q + 1e-12))).sum(-1).mean())
    return {"gruAccuracy": round(acc(Q), 4), "exactFilterAccuracy": round(acc(P), 4), "chance": round(1 / K, 3), "meanKL_exact_to_gru": round(kl, 4), "heldOutSequences": len(X), "turnsPerSequence": 14}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "gradcheck":
        gradcheck()
    else:
        out = {}
        for obj in ("A", "B"):
            m = fit(obj)
            out[obj] = evaluate(m)
            print(obj, out[obj], flush=True)
            if obj == "B":
                m.save({"model": "GRU(32)", "version": "kinora.recurrent/1", "objective": "B: KL to exact filtering posterior", "data": "simulator only (synthetic Markov chain + Gaussian features), not human conversations", "results": out})
        json.dump(out, open("recurrent_results.json", "w"), indent=2)
