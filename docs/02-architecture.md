# Hybrid reasoning and neural architecture

The mathematical engine is authoritative. Neural components supply tempered evidence or diagnostics, and a language model phrases the decision.

```text
message ─► lexical features ──┐
        ─► semantic network ──┼─► Bayes filter ─► affect update ─► behaviour choice ─► language model (wording)
        ─► language model reading (when uncertain) ┘
                               GRU tracker: diagnostic comparison only
```

## Neural components

| Component | Structure | Role |
|---|---|---|
| Semantic reading | Hashed character 1–4-gram embedding bag (4096 buckets, 48 dimensions), 48-unit tanh layer, 8-way softmax | Tempered evidence |
| Belief tracker | GRU with 32 hidden units, 6 inputs, 8 outputs, hand-written backpropagation through time | Diagnostics only |

Fusion of outside evidence is limited: its weight is tempered, models trained on synthetic data are capped low, and it can neither create hostility without an explicit cue nor erase an explicit one. Exact thresholds are not published.

The application degrades to the TypeScript engine if the Python service fails.

**From `src/ai/engine/v4/orchestrate.ts`**

```text
/**
 * One V4.1 cognitive turn, shared by typed chat and the voice custom-LLM path:
 *   1. (Python) neural semantic reading of the message → tempered evidence inside the observation step;
 *   2. TypeScript engine observes (the authoritative fallback; it always runs);
 *   3. (Python) the social-act decision is computed remotely, the TypeScript decision is computed too and compared (parity);
 *   4. (Python) the recurrent tracker is run over the person's recent messages for the diagnostics comparison with the exact filter.
 * Any Python failure degrades silently to TypeScript and is visible only in diagnostics.
 */
```

**From `src/ai/engine/engine.ts`**

```text
/**
 * One full cognitive cycle for a user message: perceive (appraise) → feel (update affect and relationship)
 * → remember → decide. Pure: the same state and text always give the same result, which is what lets the
 * server rebuild a character's state by replaying the transcript instead of trusting anything the browser
 * claims about it, and lets tests assert exact behaviour.
 */
```

**From `src/ai/engine/model.ts`**

```text
/**
 * Provider-independent language model interface. The engine decides; a model phrases. Any provider (Claude
 * Haiku today, another vendor or an in-house model later) implements this one small shape, and nothing else
 * in the engine changes.
 */
```
