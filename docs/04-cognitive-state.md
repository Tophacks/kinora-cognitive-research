# Cognitive state representation

| Layer | Representation |
|---|---|
| Belief | Probabilities over 8 readings: friendly, neutral, venting, vulnerable, playful, sarcastic, hostile, confused |
| Emotion (fast) and mood (slow) | PAD vectors, each axis clamped to [−0.95, 0.95] |
| Personality | Big Five traits, each 0..1 |
| Relationship | trust, familiarity, comfort, strain |
| Discrete emotions | Twelve coexisting intensities |
| Discourse | Dialogue acts, reciprocity, initiative and topic |
| Session memory | Facts from the current conversation only |

A reading is a hypothesis about a message, not a claim about a person's psychological state. State is rebuilt by replaying the transcript rather than trusting values from the browser.

**From `src/ai/engine/types.ts`**

```text
/**
 * Kinora character intelligence engine: shared types.
 *
 * The engine is pure TypeScript with no I/O, so the same code runs on the server (typed practice), in the
 * browser (voice conversations) and in tests. A language model is only asked to *phrase* what the engine
 * has already decided; it never owns the character's state.
 */
```

**From `src/ai/engine/memory.ts`**

```text
/**
 * Session memory: what this person told this character during this conversation. It is rebuilt from the
 * conversation each turn (the client already holds the transcript), so nothing is stored by Kinora, and it
 * vanishes with the session. Only low-risk kinds of facts are kept: a first name the person offered, what
 * they like, how they said they feel, and something coming up. Contact details are removed before this runs.
 */
```
