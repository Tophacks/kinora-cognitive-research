# Mathematical foundations

Emotion and mood are points in pleasure-arousal-dominance (PAD) space. Between messages they relax along an exact exponential solution. A NumPy implementation is in [dynamics.py](../examples/kinora_cognition/dynamics.py).

## Personality baseline

**From `src/ai/engine/affect.ts`**

```text
/**
 * Baseline affect from personality: Mehrabian (1996), "Analysis of the Big-Five personality factors in
 * terms of the PAD temperament model". Traits are centred (0..1 → −1..1); emotional stability S = −N.
 *   P = 0.21E + 0.59A + 0.19S      A = 0.15O + 0.30A − 0.57S      D = 0.25O + 0.17C + 0.60E − 0.32A
 * (the published coefficients, scaled to keep results inside the unit cube).
 */
```

## Continuous-time affect

**From `src/ai/engine/v2/continuous.ts`**

```text
/**
 * Continuous-time layered affect (V2). Layers follow ALMA's separation of personality / mood / emotion
 * (Gebhard, 2005): personality fixes a baseline B (Mehrabian's Big Five→PAD mapping), mood M is a slow state,
 * emotion E is a fast state. Kinora's equations (a simplification, not ALMA's rule set; PAD here is
 * Mehrabian & Russell's pleasure–arousal–dominance, NOT Affect Control Theory's EPA):
 *
 *   E-layer:  dE/dt = −K_E (E − R) + W·I(t)         R = B + γ ∘ (M − B)   (mood shifts the resting point)
 *   M-layer:  dM/dt = −K_M (M − B) + κ (E − M)       (mood relaxes to personality and is pulled by emotion)
 *
 * State (units): E, M ∈ [−0.95, 0.95]³ dimensionless PAD; time t in seconds.
 * Parameters: K_E, K_M, κ in s⁻¹ (half-life t½ = ln2/K); γ ∈ [0,1]³; W 3×3 dimensionless sensitivity.
 * Events: a message at time t₀ is an impulse E ← E + g·W·I (g = confidence gain); between events I = 0 and the
 * system relaxes. Because the dynamics are linear with piecewise-constant coefficients between events, the
 * solution is exact:   E(t₀+Δ) = R + (E₀ − R) e^{−K_E Δ};
 *   M(t₀+Δ) = M* + (M₀ − M*) e^{−(K_M+κ)Δ},  M* = (K_M B + κ Ē)/(K_M + κ),  Ē = (E₀+E₁)/2 (trapezoid for the coupling).
 * Both updates are convex combinations (an exponential integrator), so they are unconditionally stable and
 * monotone for any Δ ≥ 0: no step size can overshoot or oscillate. Δ is clamped to [0, 3600 s]; the clock is
 * monotone (a non-increasing timestamp yields Δ = 0).
 *
 * Parameter provenance: B's coefficients are empirical (Mehrabian 1996). Half-lives, κ, γ, impulse gains and
 * the cross-coupling are ENGINEERING ASSUMPTIONS chosen so that a reaction fades over roughly 0.5–3 minutes and
 * mood over ~10–40 minutes (plausible for a conversation; not fitted to human data).
 */
```

## Reappraisal

**From `src/ai/engine/v2/continuous.ts`**

```text
/**
 * Reappraisal (cf. EMA's reappraisal of a prior appraisal when new information arrives; Marsella & Gratch,
 * 2009): when later evidence (the language model's semantic reading) changes the belief about the previous
 * message, the *difference* between the new and old impulses is applied now. A message first read as hostile
 * and then judged to have been playful therefore eases the earlier reaction; it does not erase it.
 */
```

## Discrete emotion layer

A second layer lets several named feelings coexist on top of PAD, using leaky, saturating accumulation (from `src/ai/engine/v4/emotions.ts`):

```text
e_k(t+Δ) = e_k·2^(−Δ/h_k) + g_k·d_k·(1 − e_k)·(1 − s_k)
```

Here `h_k` is a half-life, `d_k` the drive, `g_k` a personality gain and `s_k` suppression by rival emotions. The source describes the values as hand-set and unvalidated.
