"""Train the semantic reading network. Usage: python train_semantic.py   (CPU, NumPy only, ~1 min).
Evaluations written to semantic_model.json: held-out phrases (2 per reading per language never seen in training),
leave-one-language-out transfer (does it read a language it was never trained on? expected: poorly), and a majority baseline."""
import hashlib
import json
import random
import sys

import numpy as np

from kinora_cognition.data import D, K, LANGS, READINGS, phrases
from kinora_cognition.semantic import SemanticNet, ngram_ids

R = random.Random(7)
HOLD = 2


def split(langs):
    tr, te = [], []
    for l in langs:
        for ri, r in enumerate(READINGS):
            ps = phrases(l, r)
            te += [(p, ri, l) for p in ps[-HOLD:]]
            tr += [(p, ri, l) for p in ps[:-HOLD]]
            tr += [(p, ri, l) for p in K[l][r].split("|")]  # key fragments (all training; held-out sentences stay unseen)
    return tr, te


def augment(p, ri, l, pool):
    t = p
    u = R.random()
    if u < 0.25:  # join two phrases of the same reading (same language)
        t = f"{t}, {R.choice(pool[(l, ri)])}"
    elif u < 0.35:  # code-switching: same reading, another language
        l2 = R.choice(LANGS)
        t = f"{t} {R.choice(pool[(l2, ri)])}"
    if R.random() < 0.3:
        t = t.upper() if R.random() < 0.15 else t
    t += R.choice(["", "", ".", "!", "...", "?", " !!"])
    if R.random() < 0.15:
        w = t.split(" ")
        if len(w) > 3:
            del w[R.randrange(len(w))]
        t = " ".join(w)
    return t


def train(tr, epochs=60, lr=0.01, seed=0, wd=1e-5, keep=1.0):
    net = SemanticNet.init(seed)
    pool = {}
    for p, ri, l in tr:
        pool.setdefault((l, ri), []).append(p)
    for k in [(l, ri) for l in LANGS for ri in range(8)]:
        pool.setdefault(k, [x for (l, r), v in pool.items() if r == k[1] for x in v][:6])
    params = [net.E, net.W1, net.b1, net.W2, net.b2]
    m = [np.zeros_like(x) for x in params]
    v = [np.zeros_like(x) for x in params]
    t = 0
    for ep in range(epochs):
        data = [(augment(p, ri, l, pool), ri) for p, ri, l in tr for _ in range(3)]
        R.shuffle(data)
        for i in range(0, len(data), 32):
            batch = data[i : i + 32]
            gE = np.zeros_like(net.E)
            gW1 = np.zeros_like(net.W1); gb1 = np.zeros_like(net.b1); gW2 = np.zeros_like(net.W2); gb2 = np.zeros_like(net.b2)
            for text, y in batch:
                ids = ngram_ids(text)
                if keep < 1.0 and len(ids) > 6:
                    ids = ids[np.asarray([R.random() < keep for _ in ids])]
                    if len(ids) == 0:
                        continue
                x, h, p = net.forward(ids)
                dz = p.copy(); dz[y] -= 1
                gW2 += np.outer(h, dz); gb2 += dz
                dh = (net.W2 @ dz) * (1 - h * h)
                gW1 += np.outer(x, dh); gb1 += dh
                dx = net.W1 @ dh
                np.add.at(gE, ids, dx / len(ids))
            grads = [g / len(batch) for g in (gE, gW1, gb1, gW2, gb2)]
            t += 1
            for j, (P, g) in enumerate(zip(params, grads)):
                g = g + wd * P
                m[j] = 0.9 * m[j] + 0.1 * g
                v[j] = 0.999 * v[j] + 0.001 * g * g
                P -= lr * (m[j] / (1 - 0.9**t)) / (np.sqrt(v[j] / (1 - 0.999**t)) + 1e-8)
    return net


def evaluate(net, te):
    ok = 0
    per = {}
    conf = np.zeros((8, 8), int)
    nll = 0.0
    for text, y, l in te:
        p = net.predict(text)
        yh = int(p.argmax())
        conf[y, yh] += 1
        ok += yh == y
        per.setdefault(l, [0, 0]); per[l][0] += yh == y; per[l][1] += 1
        nll -= np.log(max(p[y], 1e-9))
    return {"accuracy": round(ok / len(te), 4), "meanNLL": round(nll / len(te), 4), "n": len(te), "perLanguage": {l: round(a / n, 3) for l, (a, n) in per.items()}, "confusion": conf.tolist()}


if __name__ == "__main__":
    tr, te = split(LANGS)
    net = train(tr, epochs=20, wd=1e-3, keep=0.6)
    held = evaluate(net, te)
    # leave-one-language-out: train without a language, test on it (shows whether the model transfers to unseen languages)
    loo = {}
    for l in LANGS:
        tr2, _ = split([x for x in LANGS if x != l])
        n2 = train(tr2, epochs=12, wd=1e-3, keep=0.6)
        loo[l] = evaluate(n2, [(p, ri, l) for ri, r in enumerate(READINGS) for p in phrases(l, r)])["accuracy"]
        print("LOLO", l, loo[l], flush=True)
    digest = hashlib.sha256(json.dumps([D, K], sort_keys=True).encode()).hexdigest()[:16]
    meta = {"model": "hashed-char-ngram-embedding-bag-mlp", "version": "kinora.semantic/1", "buckets": 4096, "dim": 48, "hidden": 48, "labels": READINGS, "data": {"source": "synthetic, engineer-written, not human-annotated", "sha256": digest, "trainPhrases": len(tr), "heldOutPhrases": len(te)}, "heldOut": held, "leaveOneLanguageOut": loo, "majorityBaseline": round(1 / 8, 3), "caveat": "accuracy on real conversations unknown"}
    from kinora_cognition.semantic import SemanticNet as S
    net.save(meta)
    print(json.dumps({k: meta[k] for k in ("heldOut", "leaveOneLanguageOut")}, indent=1)[:1500])
