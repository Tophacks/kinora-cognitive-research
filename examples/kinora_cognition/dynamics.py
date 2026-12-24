"""NumPy port of the exact PAD emotion/mood relaxation in src/features/ai/engine/v2/continuous.ts (`tick`).

    R   = B + gamma * (M - B)                      emotion's resting point is pulled toward mood
    E1  = R + (E0 - R) * exp(-kE * dt)             exact solution of dE/dt = -kE (E - R)
    M1  = M* + (M0 - M*) * exp(-(kM + kappa) dt)   with M* = (kM*B + kappa*Ebar)/(kM + kappa), Ebar = (E0 + E1)/2
    strain1 = strain0 * exp(-kStrain * dt)

Status: IMPLEMENTED, parity-checked by scripts/parity.py against TS fixtures (NOT RUN by the author). No neural component.
"""
from __future__ import annotations

import numpy as np

SOFT = 0.95
MAX_DT_S = 3600.0


def soft(x):
    return np.clip(x, -SOFT, SOFT)


def tick(emotion, mood, strain, params, dt):
    """emotion/mood: length-3 (p, a, d). params: dict with baseline, gamma (3-vectors), kE, kM, kappa, kStrain."""
    dt = float(min(max(dt, 0.0), MAX_DT_S))
    E0 = np.asarray(emotion, dtype=np.float64)
    M0 = np.asarray(mood, dtype=np.float64)
    if dt <= 0:
        return E0, M0, float(strain)
    B = np.asarray(params["baseline"], dtype=np.float64)
    gamma = np.asarray(params["gamma"], dtype=np.float64)
    kE, kM, kappa, kS = (float(params[k]) for k in ("kE", "kM", "kappa", "kStrain"))
    R = B + gamma * (M0 - B)
    E1 = R + (E0 - R) * np.exp(-kE * dt)
    mK = np.exp(-(kM + kappa) * dt)
    mStar = (kM * B + kappa * (E0 + E1) / 2.0) / (kM + kappa)
    M1 = mStar + (M0 - mStar) * mK
    return soft(E1), soft(M1), float(strain) * float(np.exp(-kS * dt))
