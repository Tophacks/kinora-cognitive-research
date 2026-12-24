# Training and calibration

Conditions below are read from [train_semantic.py](../examples/train_semantic.py), [train_recurrent.py](../examples/train_recurrent.py) and [recurrent.py](../examples/kinora_cognition/recurrent.py).

## Semantic network

- Data: synthetic, engineer-written, not human-annotated. Held out: the last 2 phrases per reading per language. Keyword fragments are used for training only.
- Augmentation: phrase joining, code-switching, punctuation and casing changes, word dropping.
- Optimiser: Adam, learning rate 0.01, batch 32, weight decay 1e-3, n-gram keep rate 0.6, 20 epochs (12 for leave-one-language-out), split/augmentation seed 7.

## GRU tracker

- Simulator: sticky 8-state Markov chain (stay probability 0.55) with 6 Gaussian features (σ = 0.45).
- Data: 3,000 training sequences (seed 11), 1,500 held-out sequences (seed 999), 14 turns each.
- Optimiser: Adam, learning rate 0.01, batch 64, 600 steps, gradients clipped to [−1, 1].
- A finite-difference gradient check is provided; no recorded output is in the source.

## Filter calibration

The procedure and metrics exist. **No calibration or sensitivity outputs are recorded in the source.**

**From `src/ai/engine/calibration/fit.ts`**

```text
/**
 * Minimal calibration: coordinate descent over the observation temperature (θ scale), persistence ρ and floor ε,
 * minimising log-loss on a labelled set, optionally with a held-out split. It is *temperature scaling* in the sense of
 * Guo et al. (2017) generalised to the filter's three global knobs: it re-scales confidence, it cannot invent
 * evidence the features do not contain. Recommendations are printed, never applied automatically.
 * Overfitting warning: with n ≈ 30 the fit is a demonstration of the procedure only.
 */
```

**From `src/ai/engine/calibration/metrics.ts`**

```text
/**
 * Calibration metrics for the perception belief. For each labelled message the filter is run from a cold start
 * (uniform belief, neutral relationship) and the posterior probability of the labelled hypothesis is scored.
 *   log-loss      −mean ln p(label)                         (strictly proper; lower is better)
 *   Brier         mean Σ_z (p_z − 1[z=label])²              (strictly proper; lower is better)
 *   ECE           expected calibration error of the top-1 confidence in B equal-width bins (Naeini et al., 2015 style; to verify)
 *   accuracy      top-1 equals the label
 * With a few dozen examples the intervals are wide; report counts with every number.
 */
```

**From `src/ai/engine/calibration/sensitivity.ts`**

```text
/**
 * Parameter sensitivity analysis for the engine's hand-set constants (the `Tuning` knobs).
 *  1. Local, one-at-a-time (OAT): perturb each knob by ±20% and measure, over fixed scripted conversations,
 *     (a) the shift in the final emotion (Euclidean PAD distance), (b) the total-variation distance of the final belief, and
 *     (c) the *decision flip rate*: the share of turns whose chosen behaviour changes. Elasticity = output change per
 *     relative parameter change, so knobs are comparable.
 *  2. Global, sampled: 80 random joint perturbations (±25%, seeded PRNG, reproducible) and the standardised regression
 *     coefficients (SRC) of the flip rate on the knobs (Saltelli et al., 2008, Global Sensitivity Analysis: The Primer; to verify),
 *     which shows which knobs dominate when everything is uncertain at once.
 * Scenarios are the scripts in docs/EMOTION_EVAL_METHODOLOGY.md. The analysis says which assumptions *matter*; it does not
 * say which values are *right*.
 */
```

**From `src/ai/engine/calibration/dataset.ts`**

```text
/**
 * A labelled message set for calibration. THE BUNDLED SET IS A SMALL ILLUSTRATIVE SAMPLE WRITTEN BY THE ENGINE'S AUTHORS to
 * exercise the tooling. It is not a validation set (the authors tuned the engine on similar sentences), it is not
 * representative of real users, and nothing computed from it may be presented as evidence of accuracy. Real calibration
 * needs messages from real conversations, labelled by several independent raters for *intended meaning* (docs/EMOTION_ENGINE_V3.md §6).
 */
```
