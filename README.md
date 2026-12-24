# Kinora Cognitive Research

Public research notes from the Kinora cognitive engine: a hybrid system that keeps a probabilistic reading of each message, updates a continuous affective state, chooses a behaviour by expected utility, and leaves only the wording to a language model.

This repository is a documentation release. It is a curated copy of material from a private source repository (commit `ba1d2a4`), not a runnable product.

## Status at a glance

- Both small neural models were trained on **synthetic data**. Accuracy on real conversations is **unknown**.
- Most engine constants are **hand-set engineering assumptions**, not fitted to human data.
- **No latency benchmarks** are recorded in the source.
- Nothing was executed, retrained or re-measured to prepare this release. Numbers are copied from the source as recorded.

## Recorded results

### Semantic reading network (8 classes)

| Measure | Value |
|---|---|
| Held-out accuracy | 0.3594 (n = 128) |
| Majority baseline | 0.125 |
| Held-out mean negative log-likelihood | 1.7987 |
| Leave-one-language-out accuracy | 0.1562 to 0.5625 |

Conditions: synthetic, engineer-written phrases in 8 languages; 896 training and 128 held-out.

### GRU belief tracker against the exact Bayes filter

| Training objective | GRU accuracy | Exact filter accuracy | Mean KL (exact to GRU) |
|---|---|---|---|
| A: cross-entropy to the true latent reading | 0.5798 | 0.5935 | 0.0466 |
| B: KL to the exact filtering posterior | 0.5938 | 0.5935 | 0.0037 |

Conditions: simulator only; 1,500 held-out sequences of 14 turns; chance 0.125. See [evaluation](docs/06-evaluation.md).

## Contents

| Document | Topic |
|---|---|
| [01 Mathematical foundations](docs/01-mathematical-foundations.md) | Affect dynamics and governing equations |
| [02 Architecture](docs/02-architecture.md) | Hybrid reasoning and neural components |
| [03 Perception and decisions](docs/03-bayesian-perception-and-decisions.md) | Bayes filter, expected utility, value of information |
| [04 State representation](docs/04-cognitive-state.md) | What the engine holds between turns |
| [05 Training and calibration](docs/05-training-and-calibration.md) | Data, optimisation, calibration procedure |
| [06 Evaluation](docs/06-evaluation.md) | Results, comparisons, efficiency |
| [07 Limitations](docs/07-limitations.md) | Limitations and failure mechanisms |
| [08 References](docs/08-references.md) | Literature cited in the source |

- [`results/`](results) holds the original result and model-metadata files, unchanged.
- [`examples/`](examples) holds selected source files, unchanged. They are for reading: the training data and weights they depend on are not included.

## Not included

Model weights and checkpoints, training and calibration datasets, credentials, service authentication code, prompts, character data, safety rules, hand-set weight tables and behaviour-selection policy.

## Reading the source excerpts

Blocks marked "From `path`" are copied verbatim from source comments. Paths refer to the private repository. Comments may mention design documents (`docs/EMOTION_*.md` and others) that were not present in the source repository and are not reproduced here.
