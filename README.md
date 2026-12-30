# Course Recommendation Agent

A CLI that turns a student profile (background, goals and self-reported skills) into an ordered learning path. In LLM mode an OpenAI model maps the profile to catalogue skills; a deterministic planner then resolves prerequisites and explains every selected module. The small catalogue is illustrative teaching modules, not claims about real course offerings or links.

## Quick start

Requires Python 3.10+; only the standard library is used. From the repository root:

```sh
python agent.py --list
python agent.py --mode offline --profile examples/analyst.json
python agent.py --mode offline
python -m unittest -v
```

Omit `--profile` for interactive prompts. The `examples/` directory contains four synthetic profiles and their generated offline text outputs. The JSON schema is an object with non-empty string fields `background` and `goals`, and a `known_skills` array of strings. Use catalogue skill IDs shown by `--list`; case, spaces and hyphens are normalized. Unrecognized skills are reported, not assumed.

## LLM mode

Set `OPENAI_API_KEY` in your environment, then run:

```sh
python agent.py --mode llm --profile examples/ml.json
```

For example, PowerShell: `$env:OPENAI_API_KEY = "your-key"`; a POSIX shell: `export OPENAI_API_KEY="your-key"`. Do not commit keys. The default model is `gpt-4o-mini`; override with `--model` or `OPENAI_MODEL`. This mode requires network access, an OpenAI account and API quota and may incur API charges. It sends the profile and skill descriptions to OpenAI. Avoid putting private information in a profile unless appropriate for that service. API errors or malformed responses are reported; there is no silent switch to the offline baseline.

## Approach

1. Validate profile and catalogue. Match only explicit known skills; unknown names remain visible.
2. The LLM receives the profile and closed list of skills, returning target IDs and a short rationale in JSON. IDs and response shape are checked before use; it cannot introduce a course into the path. Offline mode instead uses explicit goal keywords and is a deterministic baseline, not an LLM.
3. A depth-first traversal adds unmet prerequisites before each target, deduplicates shared skills, detects cycles and reports unsupported goals. The output states whether each module is a direct target or a prerequisite for a later module.

## Tests and tradeoffs

`python -m unittest -v` covers prerequisite order and deduplication, known and unknown skills, invalid input, cycles and mocked model responses including an invented ID. The four included outputs were generated in offline mode. The model integration is mocked in tests; a live API call was not tested in this build.

The catalogue has one provider per skill and binary self-reported knowledge; it does not model proficiency, time, price, availability or learning preferences. The model can misunderstand a goal even when its IDs are valid, so review its target rationale. Offline matching covers only a few domains and does not interpret the background. With more time: evaluate on diverse real profiles, add verified course sources and alternatives, proficiency levels and user feedback, and test the live provider integration.
