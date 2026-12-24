"""Neural semantic reading: a small hashed character-n-gram embedding-bag network (NumPy, trained by train_semantic.py).

    x = mean over hashed char n-grams (n = 1..4) of embedding rows      (language-agnostic: no keyword list, works on any script)
    h = tanh(x W1 + b1);   p = softmax(h W2 + b2)                       p over Kinora's 8 readings

STATUS (be precise): FUNCTIONAL and TRAINED, but on SYNTHETIC data written by the engineer (see data.py). It is not a pretrained
foundation model, it was not trained on real conversations, and its accuracy on real speech is UNKNOWN. It is used as *tempered
evidence* (the TS side fuses it like the model's semantic reading), never as ground truth.
"""
from __future__ import annotations

import json
import os
import unicodedata
import zlib

import numpy as np

from .data import READINGS

BUCKETS = 4096
DIM = 48
HID = 48
MODEL_PATH = os.path.join(os.path.dirname(__file__), "semantic_model.npz")
META_PATH = os.path.join(os.path.dirname(__file__), "semantic_model.json")


def norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower().strip()[:400]


def ngram_ids(text: str) -> np.ndarray:
    t = f" {norm(text)} "
    ids = []
    for n in (1, 2, 3, 4):
        for i in range(len(t) - n + 1):
            g = t[i : i + n]
            if n == 1 and g == " ":
                continue
            ids.append(zlib.crc32(g.encode("utf-8")) % BUCKETS)
    return np.asarray(ids or [0], dtype=np.int64)


class SemanticNet:
    def __init__(self, E, W1, b1, W2, b2):
        self.E, self.W1, self.b1, self.W2, self.b2 = E, W1, b1, W2, b2

    @staticmethod
    def init(seed=0):
        r = np.random.default_rng(seed)
        return SemanticNet(r.normal(0, 0.1, (BUCKETS, DIM)), r.normal(0, DIM**-0.5, (DIM, HID)), np.zeros(HID), r.normal(0, HID**-0.5, (HID, len(READINGS))), np.zeros(len(READINGS)))

    def forward(self, ids):
        x = self.E[ids].mean(axis=0)
        h = np.tanh(x @ self.W1 + self.b1)
        z = h @ self.W2 + self.b2
        z = z - z.max()
        p = np.exp(z)
        p /= p.sum()
        return x, h, p

    def predict(self, text: str) -> np.ndarray:
        return self.forward(ngram_ids(text))[2]

    def save(self, meta: dict):
        np.savez_compressed(MODEL_PATH, E=self.E.astype(np.float32), W1=self.W1.astype(np.float32), b1=self.b1.astype(np.float32), W2=self.W2.astype(np.float32), b2=self.b2.astype(np.float32))
        json.dump(meta, open(META_PATH, "w"), indent=2, sort_keys=True)

    @staticmethod
    def load():
        if not os.path.exists(MODEL_PATH):
            return None
        z = np.load(MODEL_PATH)
        return SemanticNet(*(z[k].astype(np.float64) for k in ("E", "W1", "b1", "W2", "b2")))


def load_meta() -> dict | None:
    return json.load(open(META_PATH)) if os.path.exists(META_PATH) else None
