# Limitations and failure mechanisms

## Data and validation

- Both neural models use synthetic data. Real-conversation accuracy is unknown.
- The GRU result applies only to the simulator that generated its data.
- The calibration sample is small, written by the engine's authors, and unsuitable as evidence of accuracy.
- Observation weights, half-lives and gains are engineering assumptions, not fitted to people.

## Observed in the recorded results

These are readings of the [confusion matrix](06-evaluation.md#confusion-matrix).

- Hostile messages were read as playful more often (8 of 16) than as hostile (6 of 16).
- Friendly (2 of 16) and venting (3 of 16) were recognised poorly.
- Transfer to unseen languages is weak for some, for example ja (0.1562) and zh (0.1719).

## Perception

- English lexical patterns have limited recall for unusual phrasing.
- The multilingual lexicon is small, has no morphology or non-English negation handling, and does not cover every script.
- Prosody does not identify emotion. Pitch estimation is simple, laughter and frustration are not detected from audio, and nothing is validated on real speakers.

## Implementation and verification

- The Python/TypeScript parity script is marked as not run by the author.
- The optional FastAPI wrapper is marked as not run.
- The live language-model API path was not exercised by the author.
- Expressive voice delivery has no experimentally verified behaviour.
- Response-contract checks are heuristic and limited to English patterns.
- Session limits and counters live in process memory, so they are per instance on multi-instance or serverless deployments.

## Scope

The system simulates character behaviour. It is not a psychological model of real people and makes no claim about real feelings.
