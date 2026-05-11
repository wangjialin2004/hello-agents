# Intent Routing

This project routes each user turn into one of three strategies:

- `simple`: direct answers or ordinary conversation
- `react`: tool use, search, retrieval, calculation, or action-oriented tasks
- `plan`: explicit planning, decomposition, roadmap, or multi-step execution

## How classification works

The intent classifier uses a `rules + LLM` flow:

1. Extract explicit signals from the latest input.
2. Reuse the previous route for clear follow-up turns.
3. Pick a specialized route immediately when only one keyword group matches.
4. Use the LLM only for route conflicts or longer ambiguous inputs.

The LLM classifier now prefers a minimal output contract: it should return exactly one token, `simple`, `react`, or `plan`. The parser still accepts legacy JSON or explanatory text as a compatibility fallback, but the primary path is single-token classification.
The default LLM fallback threshold is 12 characters, which helps short but still ambiguous requests reach classification more often.

If the LLM classifier returns an invalid route output, the system records the error in trace data and safely falls back to `simple`.

## Trace fields

The browser trace panel and API responses expose the main routing evidence:

- `route` and `requested_route`
- `route_source`
- `matched_routes`
- `recent_route`
- `follow_up`
- `reason`
- `confidence`
- `signals`
- `llm_route`
- `fallback_route`

This keeps routing behavior inspectable while preserving backward compatibility with the existing trace payload.
