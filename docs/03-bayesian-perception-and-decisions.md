# Bayesian perception and decision-making

## Perception as a discrete Bayes filter

The weights of the observation model and context prior are not published.

**From `src/ai/engine/v2/hypotheses.ts`**

```text
/**
 * Probabilistic perception (V2).
 *
 * The character keeps a belief b_t(z) over a small set of competing readings z of what the person's latest
 * message *meant* (friendly, venting, playful teasing, sarcastic, genuinely hostile, …), rather than
 * committing to one label. The belief is updated with a discrete Bayes filter:
 *
 *   b_t(z) ∝ L(o_t | z) · Σ_{z'} T(z | z'; S_t) · b_{t−1}(z')
 *
 * z   hidden reading of the interaction (8 values, `HYPOTHESES`)
 * o_t observed evidence: a feature vector x_t extracted from the text (`extractFeatures`)
 * L   observation model, log-linear:  log L(o|z) = Σ_f θ[z][f]·x_f   (a naive-Bayes / softmax-regression form)
 * T   transition model: with probability ρ the reading persists, otherwise it is redrawn from a
 *     relationship-dependent prior π(z | S) (warm, trusted conversations make playfulness likelier a priori;
 *     strained ones make hostility and sarcasm likelier)
 *
 * This is a lightweight Kinora adaptation of ideas from Bayesian filtering (Thrun et al., 2005) and from the
 * Bayesian affect-control line of work (Hoey et al.); it is NOT an implementation of BayesAct or of Affect
 * Control Theory, and the θ weights below are hand-set engineering assumptions, not fitted to data.
 * A reading is a *hypothesis about the message*, never a claim about the person's actual psychological state.
 */
```

**From `src/ai/engine/v2/hypotheses.ts`**

```text
/** Time update: b⁻(z) = Σ_{z'} T(z|z') b(z') with T(z|z') = ρ·1[z=z'] + (1−ρ)·π(z|S). */
```

## Decision under uncertainty

Utility, harm and cost tables are not published.

**From `src/ai/engine/v2/plan.ts`**

```text
/**
 * Social reasoning and behaviour selection under uncertainty (V2).
 *
 *   a* = argmax_{a ∈ Allowed}  E_{z∼b}[U(a,z,S)] − λ·R(a) − μ·C(a)
 *
 * with U built from the character's goals, R the expected social harm of acting on the wrong reading, and C a
 * relative computational/latency cost. Hard constraints (safety and the person's autonomy) *remove* actions
 * before the argmax instead of being weighted penalties. This is a one-step (myopic) expected-utility policy
 * over a belief state — the decision core of a POMDP controller without solving for long-horizon policies
 * (Kaelbling, Littman & Cassandra, 1998), chosen for latency (O(|A|·|Z|) ≈ 120 multiply-adds) and
 * explainability. "Clarify" is valued by the value of information: VOI = E_z[max_a U(a,z)] − max_a E_z[U(a,z)],
 * so the character asks only when the answer would change what it does (Howard, 1966, information value theory).
 */
```
