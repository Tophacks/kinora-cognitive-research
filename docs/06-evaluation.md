# Evaluation

Source files: [semantic_model.json](../results/semantic_model.json), [recurrent_results.json](../results/recurrent_results.json). Nothing was re-run for this release.

## Semantic network: held-out phrases (n = 128)

Accuracy 0.3594, mean negative log-likelihood 1.7987, majority baseline 0.125.

| Language | Held-out accuracy | Leave-one-language-out accuracy |
|---|---|---|
| de | 0.312 | 0.2031 |
| en | 0.25 | 0.25 |
| es | 0.25 | 0.3281 |
| fr | 0.375 | 0.25 |
| hi | 0.312 | 0.2344 |
| ja | 0.625 | 0.1562 |
| pt | 0.375 | 0.5625 |
| zh | 0.375 | 0.1719 |

The two columns use different test sets. Leave-one-language-out trains without a language and tests on all of its phrases.

### Confusion matrix

Rows are true labels, columns are predictions, 16 examples per row.

| true \ predicted | fri | neu | ven | vul | pla | sar | hos | con |
|---|---|---|---|---|---|---|---|---|
| friendly | 2 | 0 | 3 | 4 | 1 | 1 | 1 | 4 |
| neutral | 1 | 8 | 4 | 0 | 0 | 1 | 0 | 2 |
| venting | 0 | 5 | 3 | 4 | 1 | 0 | 0 | 3 |
| vulnerable | 0 | 2 | 5 | 4 | 0 | 1 | 0 | 4 |
| playful | 0 | 5 | 3 | 2 | 5 | 1 | 0 | 0 |
| sarcastic | 3 | 0 | 2 | 0 | 1 | 8 | 1 | 1 |
| hostile | 1 | 0 | 1 | 0 | 8 | 0 | 6 | 0 |
| confused | 0 | 1 | 1 | 1 | 2 | 0 | 1 | 10 |

## GRU compared with the exact filter

| Objective | GRU accuracy | Exact accuracy | Mean KL (exact to GRU) |
|---|---|---|---|
| A | 0.5798 | 0.5935 | 0.0466 |
| B | 0.5938 | 0.5935 | 0.0037 |

1,500 held-out simulated sequences, 14 turns each, chance 0.125.

The exact filter is Bayes-optimal for this simulator. Objective B's 0.0003 lead over it is best read as sampling variation, not as the GRU outperforming it.

## Latency and efficiency

**No latency or throughput measurements are recorded.** The source contains only design estimates, which are not benchmarks:

- Behaviour selection: about 120 multiply-adds for the one-step policy.
- Two-step lookahead: about 320 cheap evaluations.
- Training both models: about 1 minute on CPU.

## Other comparisons

The source defines engine baselines and evaluation conditions for comparing model output with and without the engine. **No results from those comparisons are recorded**, and there is no comparison against external or third-party models.
