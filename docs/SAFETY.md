# Safety & Grounding Boundaries

- **Prompt-injection heuristics**: `cortex/safety.py` flags suspicious instructions embedded in retrieved chunks and surfaces them in `warnings` and `safety_flags`.
- **Citation ID verification**: LLM responses are checked so every cited UUID exists in the retrieved evidence set; otherwise the pipeline abstains.
- **Lexical grounding score**: Measures term overlap between answer and cited evidence. This is a heuristic check, not factual entailment.
- **Loopback only**: No authentication or multi-tenant isolation is included. Use only synthetic or non-sensitive data.
