# literllm scope

## Summary

literllm is litellm's API for four providers (OpenAI, Anthropic, Gemini
on Google AI Studio and Deepgram) on `httpx` alone, with litellm's
callback hook and its PostHog logger. litellm stays the reference through
knork: its fixes, its tests and its price map keep coming in by sync, and
the provider API docs win when litellm and a provider disagree.

It is mostly a demonstration of knork: a library built from references,
held to the upstream it trails by ported tests, a differential run and a
scorecard.

## Tradeoff

Knorking is more work than depending. It is worth it when it buys
something concrete; the block below says what that is here, measured
against the upstream, and what it costs.

In the owner's words: "litellm for the four providers I use, at a
fraction of the install and import cost, kept current by knork. (mostly a
demonstration of knork)"

literllm would rejoin litellm if litellm shipped a core distribution
under 20 MB installed that imports in under 200 ms, for example a Rust
core with lazy imports. It would stop following litellm if litellm
removed its Python provider transformations and its tests stopped
describing the wire, since those transformations and tests are what
literllm ports.

<!-- knork:tradeoff -->
**What it buys**

| Measure | Upstream | Derived | Derived / upstream |
|---|---|---|---|
| `import_ms` (import time, ms) | 1,195.7 | 1.8 | 0.002 (target: at most 0.25) |
| `import_rss_mb` (memory after import, MB) | 236 | 0.4 | 0.002 (target: at most 0.35) |
| `modules_loaded` (modules loaded on import) | 3,209 | 7 | 0.002 |
| `installed_mb` (installed size with exclusive dependencies, MB) | 237.1 | 2.7 | 0.011 (target: at most 0.05) |
| `exclusive_deps` (dependencies nothing else needs) | 56 | 7 | 0.125 |

Upstream baseline measured 2026-12-18.

**What it costs**

- Upstream commits in scope (litellm): 116.1 a month in the used capabilities, 24.5 a month in the reserved ones (12-month average). Each one is triaged.
- Upstream test files in scope (litellm): 71. Each is ported or recorded with a reason, and kept passing.
- Upstream releases (litellm): 22.5 a month; the latest is v1.114.2 (2026-12-18).
- Sync: monthly, capped at $5 a run; ports over 80 changed lines wait for review.
- This is more work than a dependency; you will own every line in scope.
<!-- /knork:tradeoff -->

## Inventory

None. literllm is `synthetic`: there is no application being cut over and
so nothing to scan. The owner named the capabilities directly; the
surface below is litellm's names and keyword arguments for those
capabilities.

<!-- knork:inventory -->
No inventory: this derived library is built from references, not cut from a dependency.
Upstream change in those parts (litellm, pin `a6bac0cd0284`):

| Capability | Tier | Commits, 6 months | Commits, 12 months | Commits since pin | Test files | Authors, 90 days |
|---|---|---|---|---|---|---|
| `chat` | used | 512 | 819 | 62 | 35 | 60 |
| `stt` | used | 37 | 41 | 1 | 7 | 8 |
| `image` | used | 83 | 117 | 7 | 6 | 26 |
| `pricing` | used | 320 | 392 | 16 | 17 | 41 |
| `limits` | used | 17 | 26 | 2 | 1 | 6 |
| `errors` | used | 110 | 138 | 7 | 3 | 30 |
| `callbacks` | used | 65 | 83 | 5 | 2 | 20 |
| `prompt_caching` | reserved | 58 | 71 | 5 | 2 | 19 |
| `embeddings` | reserved | 11 | 13 | 1 | 3 | 3 |
| `openai_responses` | reserved | 199 | 223 | 14 | 10 | 34 |
| `gemini_transcription` | reserved | 12 | 12 | 3 | 2 | 4 |
<!-- /knork:inventory -->

## Surface and exclusions

Used capabilities, held to verification:

- `chat`: `completion` and `acompletion` for OpenAI, Anthropic and
  Gemini, streamed or not, with a fixed keyword list (messages with text,
  image and file parts; tools; `response_format`, as a dict or a pydantic
  model class; `reasoning_effort`; `service_tier`; `web_search_options`),
  plus `stream_chunk_builder`.
- `stt`: `transcription` and `atranscription` for Deepgram and OpenAI.
- `image`: `image_generation` and `aimage_generation` for Gemini and
  OpenAI, including Gemini's `imageConfig`.
- `pricing`: `cost_per_token`, `completion_cost`, `model_cost` and the
  `response_cost` on every response.
- `limits`: `get_max_tokens`, `get_supported_openai_params` and the
  price-map lookups `supports_function_calling`, `supports_response_schema`
  and `supports_reasoning`.
- `errors`: litellm's exception class names, status codes and the
  mapping from provider error replies to them.
- `callbacks`: `literllm.callbacks` with `CustomLogger`'s success and
  failure hooks, sync and async, and the PostHog logger.

Reserved capabilities, tracked and not built:

- `prompt_caching`: provider-side caching is a request parameter callers
  may start sending.
- `embeddings`: the next endpoint a caller of these providers asks for.
- `openai_responses`: OpenAI is moving new model features to the
  Responses API.
- `gemini_transcription`: Gemini's dedicated transcription path, beside
  audio parts in chat.

Exclusions:

- `proxy`: literllm is a library; it runs no gateway.
- `router`: fallback and load balancing belong to the caller.
- `caching`: no response caching.
- `enterprise`: unused, and under its own license.
- `rust`: a compiled core is the size this library exists to avoid.

Data: litellm's `model_prices_and_context_window.json` is synced verbatim
to `data/`. `tools/prices.py --write` generates the copy that ships in the
package, filtered to the four providers; `tools/prices.py --check` fails
when the two disagree.

## References

litellm is the anchor, the oracle and the data source, at precedence 2.
Its license, read from `LICENSE` at the pin, is MIT for everything outside
`litellm/enterprise/`, which is excluded. The four providers' API docs
(OpenAI, Anthropic, Gemini, Deepgram) are spec at precedence 1: when a
provider's documentation contradicts litellm, the provider wins, and the
difference is recorded in `DIVERGENCES.md`.

Every capability is `adapt`: literllm keeps litellm's public names,
keyword arguments and OpenAI-shaped responses, with its own internals (no
pydantic, no openai SDK, one module per provider).

## Verification and divergences

The standard: at least as good as litellm on everything in scope, and
better on size and speed. The level is `wire`: what literllm sends and
how it reads the reply.

Oracles:

- Ported tests. litellm's unit tests for the mapped files are recorded
  test by test in `tests.jsonl`: ported under `tests/ported/`, or not
  applicable with a reason that names a divergence.
- Differential. The corpus under `tests/differential/` runs every case
  through litellm and through literllm, both pointed at one local
  recording HTTP server with the same `api_base` and key, and compares the
  request each sends and what each returns (projected to the fields a
  caller reads): chat cases C1 to C20, transcription S1 to S6, images I1
  to I5, pricing and limits P1 to P5 and L1 to L2, callbacks K1 to K4.

`oracle_isolated`: litellm is installed only in the `oracle` dependency
group, and no test reads a provider key (the test setup removes them from
the environment).

Every intended difference is in `DIVERGENCES.md`, with its stance.

## Adoption policy

The `balanced` preset: security fixes are ported and stop for review at
once; bugfixes and data updates port automatically after a soak of 7 and
3 days; performance changes become reviewed ports after 14 days;
deprecations and breaking changes become briefs at once; features become
briefs after 30 days and two releases; internal changes are ignored.

Sync runs monthly. A run is capped at $5, an automatic port at 80 changed
lines (larger ones wait for review), and the lag targets are 2 days for
security and 30 for bugfixes. The reviewer is @mahmoud.

## Risk record

- No inventory, and coupling is unchecked: the kind is `synthetic` and
  this library was scoped without an application. Whether an application
  gets rid of litellm depends on what else it installs. The first one also
  used dspy, which required litellm up to 3.4.1, so litellm stayed.
- No live provider call backs the wire shapes. Parity is with litellm
  1.113.3, not with the providers as they answer today, and parity
  includes litellm's bugs until a spec says otherwise.
- litellm is moving provider execution into a Rust binary
  (`litellm/rust_bridge`, 59 MB). That is the detach condition in
  progress.
- `get_max_tokens` and the `supports_*` lookups (`litellm/utils.py`), the
  pydantic `response_format` conversion (`litellm/llms/base_llm/base_utils.py`)
  and the transcription dispatch (`litellm/main.py`) are unmapped on
  purpose: `utils.py` and `main.py` take thousands of commits a year. Only
  the differential cases pin them (L1, L3, C21, S1 to S6).
- Measures are taken in clean Python 3.12 venvs on the developer's
  machine, one package per venv.
- The stage stops at `shadow`: there is no application to cut over.

## Publication

`published`: literllm itself is released. litellm is MIT outside
`litellm/enterprise/`, which is excluded and unused, so no license note
applies.

## Amendments

- 2026-12-18: first version, from the interview of 2026-12-18. Asked by: @mahmoud.
- 2026-12-19: stage oracle to shadow; every upstream test in scope is triaged and the library exists. Asked by: @mahmoud.
- 2026-12-19: surface gains the `supports_*` lookups and `response_format` as a pydantic class, and `dict(obj)` iterates like pydantic; found porting the first application's dspy programs (briefs/2026-12-19_dspy-gaps.md). No Contract change. Asked by: @mahmoud.

## Contract

```toml
schema = 1
name = "literllm"
kind = "synthetic"
stage = "shadow"
distribution = "published"
code = ["src/literllm/**"]
tests = ["tests/**"]
check = "uv run --group oracle pytest -q"

[tools]
tests = "python3 .knork/literllm/tools/tests.py"

[motive]
reasons = ["size", "speed"]
note = "litellm for the four providers I use, at a fraction of the install and import cost, kept current by knork. (mostly a demonstration of knork)"

[[measure]]
name = "import_ms"
unit = "import time, ms"
motives = ["speed"]
upstream = 'python3 .knork/literllm/tools/measure.py import_ms litellm --python "$(sh .knork/literllm/tools/venv.sh upstream 1.113.3)"'
derived = 'python3 .knork/literllm/tools/measure.py import_ms literllm --python "$(sh .knork/literllm/tools/venv.sh derived)"'

[[measure]]
name = "import_rss_mb"
unit = "memory after import, MB"
motives = ["size"]
upstream = 'python3 .knork/literllm/tools/measure.py import_rss_mb litellm --python "$(sh .knork/literllm/tools/venv.sh upstream 1.113.3)"'
derived = 'python3 .knork/literllm/tools/measure.py import_rss_mb literllm --python "$(sh .knork/literllm/tools/venv.sh derived)"'

[[measure]]
name = "modules_loaded"
unit = "modules loaded on import"
motives = ["speed"]
upstream = 'python3 .knork/literllm/tools/measure.py modules_loaded litellm --python "$(sh .knork/literllm/tools/venv.sh upstream 1.113.3)"'
derived = 'python3 .knork/literllm/tools/measure.py modules_loaded literllm --python "$(sh .knork/literllm/tools/venv.sh derived)"'

[[measure]]
name = "installed_mb"
unit = "installed size with exclusive dependencies, MB"
motives = ["size"]
upstream = 'python3 .knork/literllm/tools/measure.py installed_mb litellm --python "$(sh .knork/literllm/tools/venv.sh upstream 1.113.3)"'
derived = 'python3 .knork/literllm/tools/measure.py installed_mb literllm --python "$(sh .knork/literllm/tools/venv.sh derived)"'

[[measure]]
name = "exclusive_deps"
unit = "dependencies nothing else needs"
motives = ["size"]
upstream = 'python3 .knork/literllm/tools/measure.py exclusive_deps litellm --python "$(sh .knork/literllm/tools/venv.sh upstream 1.113.3)"'
derived = 'python3 .knork/literllm/tools/measure.py exclusive_deps literllm --python "$(sh .knork/literllm/tools/venv.sh derived)"'

[[target]]
metric = "installed_mb"
max_ratio = 0.05

[[target]]
metric = "import_ms"
max_ratio = 0.25

[[target]]
metric = "import_rss_mb"
max_ratio = 0.35

[[exit]]
kind = "rejoin"
when = "litellm ships a core distribution under 20 MB installed that imports in under 200 ms (for example a Rust core with lazy imports)"
probe = ""

[[exit]]
kind = "detach"
when = "litellm removes the Python provider transformations and its tests stop describing the wire"
probe = ""

[[capability]]
name = "chat"
tier = "used"

[[capability]]
name = "stt"
tier = "used"

[[capability]]
name = "image"
tier = "used"

[[capability]]
name = "pricing"
tier = "used"

[[capability]]
name = "limits"
tier = "used"

[[capability]]
name = "errors"
tier = "used"

[[capability]]
name = "callbacks"
tier = "used"

[[capability]]
name = "prompt_caching"
tier = "reserved"
why = "provider-side caching is a request parameter callers may start sending"

[[capability]]
name = "embeddings"
tier = "reserved"
why = "the next endpoint a caller of these providers asks for"

[[capability]]
name = "openai_responses"
tier = "reserved"
why = "OpenAI is moving new model features to the Responses API"

[[capability]]
name = "gemini_transcription"
tier = "reserved"
why = "Gemini's dedicated transcription path, beside audio parts in chat"

[[exclude]]
area = "proxy"
upstream = "litellm"
paths = ["litellm/proxy*"]
why = "literllm is a library; it runs no gateway"

[[exclude]]
area = "router"
upstream = "litellm"
paths = ["litellm/router*"]
why = "fallback and load balancing belong to the caller"

[[exclude]]
area = "caching"
upstream = "litellm"
paths = ["litellm/caching/**"]
why = "no response caching"

[[exclude]]
area = "enterprise"
upstream = "litellm"
paths = ["litellm/enterprise/**"]
why = "unused, and under its own license"

[[exclude]]
area = "rust"
upstream = "litellm"
paths = ["litellm/rust/**", "litellm/rust_bridge/**"]
why = "a compiled core is the size this library exists to avoid"

[[upstream]]
id = "litellm"
roles = ["anchor", "oracle", "data"]
kind = "git"
url = "https://github.com/BerriAI/litellm"
package = "PyPI:litellm"
license = "MIT"
precedence = 2
release_tags = "v*"

[[upstream.map]]
capability = "chat"
code = [
  "litellm/chat_completions/**",
  "litellm/llms/openai/openai.py",
  "litellm/llms/openai/common_utils.py",
  "litellm/llms/openai/chat/*.py",
  "litellm/llms/anthropic/chat/*.py",
  "litellm/llms/anthropic/common_utils.py",
  "litellm/llms/gemini/chat/**",
  "litellm/llms/gemini/common_utils.py",
  "litellm/llms/vertex_ai/gemini/**",
  "litellm/litellm_core_utils/streaming_chunk_builder_utils.py",
]
tests = [
  "tests/unit/llms/openai/chat/test_openai_gpt_transformation.py",
  "tests/unit/llms/openai/test_gpt_reasoning_transformation.py",
  "tests/unit/llms/openai/test_is_model_gpt_5_model.py",
  "tests/unit/llms/openai/test_o_series_transformation.py",
  "tests/unit/llms/openai/test_openai.py",
  "tests/unit/llms/openai/test_openai_common_utils.py",
  "tests/unit/llms/openai/test_openai_empty_response.py",
  "tests/unit/llms/anthropic/chat/test_*.py",
  "tests/unit/llms/anthropic/test_anthropic_common_utils.py",
  "tests/unit/llms/anthropic/test_anthropic_output_format_filter.py",
  "tests/unit/llms/anthropic/test_anthropic_reasoning_effort.py",
  "tests/unit/llms/anthropic/test_anthropic_schema_filter.py",
  "tests/unit/llms/anthropic/test_anthropic_structured_output.py",
  "tests/unit/llms/anthropic/test_message_sanitization.py",
  "tests/unit/llms/gemini/test_gemini_client_setup.py",
  "tests/unit/llms/gemini/test_gemini_common_utils.py",
  "tests/unit/llms/gemini/test_gemini_streaming.py",
  "tests/unit/llms/vertex_ai/gemini/test_*.py",
  "tests/unit/litellm_core_utils/test_streaming_chunk_builder_utils.py",
  "tests/unit/litellm_core_utils/test_streaming_chunk_builder_server_tool_use.py",
]
local = [
  "src/literllm/chat.py",
  "src/literllm/_stream.py",
  "src/literllm/providers/openai.py",
  "src/literllm/providers/anthropic.py",
  "src/literllm/providers/_anthropic_envelope.py",
  "src/literllm/providers/gemini.py",
  "src/literllm/providers/_gemini_schema.py",
]
transform = "adapt"

[[upstream.map]]
capability = "stt"
code = [
  "litellm/llms/deepgram/**",
  "litellm/llms/openai/transcriptions/*.py",
]
tests = [
  "tests/unit/llms/deepgram/test_*.py",
  "tests/unit/llms/deepgram/audio_transcription/test_*.py",
  "tests/unit/llms/openai/transcriptions/test_gpt_transcribe.py",
  "tests/unit/llms/openai/transcriptions/test_openai_transcriptions_handler.py",
  "tests/unit/llms/openai/transcriptions/test_transcription_duration_hidden.py",
  "tests/unit/llms/openai/transcriptions/test_whisper_transformation.py",
]
local = [
  "src/literllm/audio.py",
  "src/literllm/providers/deepgram.py",
  "src/literllm/providers/openai.py",
]
transform = "adapt"

[[upstream.map]]
capability = "image"
code = [
  "litellm/images/main.py",
  "litellm/llms/gemini/image_generation/**",
  "litellm/llms/gemini/empty_image_response.py",
  "litellm/llms/gemini/image_usage_transformation.py",
  "litellm/llms/openai/image_generation/*.py",
]
tests = [
  "tests/unit/llms/gemini/image_generation/test_gemini_image_usage.py",
  "tests/unit/llms/gemini/test_gemini_image_generation_transformation.py",
  "tests/unit/llms/gemini/test_empty_image_response.py",
  "tests/unit/llms/gemini/test_image_usage_transformation.py",
  "tests/unit/llms/openai/image_generation/test_gpt_transformation.py",
  "tests/unit/llms/openai/image_generation/test_openai_image_generation_extra_headers.py",
]
local = [
  "src/literllm/images.py",
  "src/literllm/providers/gemini.py",
  "src/literllm/providers/openai.py",
]
transform = "adapt"

[[upstream.map]]
capability = "pricing"
code = [
  "litellm/cost_calculator.py",
  "litellm/litellm_core_utils/llm_cost_calc/**",
  "litellm/llms/gemini/cost_calculator.py",
  "litellm/llms/anthropic/cost_calculation.py",
  "litellm/llms/openai/cost_calculation.py",
]
tests = [
  "tests/unit/litellm_core_utils/llm_cost_calc/test_*.py",
  "tests/unit/llms/gemini/test_cost_calculator.py",
  "tests/unit/llms/anthropic/test_cost_calculation_dict_safety.py",
  "tests/unit/llms/openai/test_cost_calculation.py",
  "tests/unit/test_cost_calculator.py",
]
local = [
  "src/literllm/cost.py",
  "src/literllm/model_prices.json",
]
transform = "adapt"

[[upstream.map]]
capability = "limits"
code = ["litellm/litellm_core_utils/get_supported_openai_params.py"]
tests = ["tests/unit/litellm_core_utils/test_get_supported_openai_params.py"]
local = [
  "src/literllm/_models.py",
]
transform = "adapt"

[[upstream.map]]
capability = "errors"
code = [
  "litellm/exceptions.py",
  "litellm/litellm_core_utils/exception_mapping_utils.py",
]
tests = [
  "tests/unit/litellm_core_utils/test_exception_mapping_utils.py",
  "tests/unit/test_exception_mapping_request_attribute.py",
  "tests/unit/llms/openai/test_openai_authentication_error.py",
]
local = [
  "src/literllm/exceptions.py",
  "src/literllm/_http.py",
]
transform = "adapt"

[[upstream.map]]
capability = "callbacks"
code = [
  "litellm/integrations/custom_logger.py",
  "litellm/integrations/custom_batch_logger.py",
  "litellm/integrations/posthog.py",
  "litellm/types/integrations/posthog.py",
]
tests = [
  "tests/unit/integrations/test_custom_logger.py",
  "tests/unit/integrations/test_posthog.py",
]
local = [
  "src/literllm/_callbacks.py",
  "src/literllm/integrations/posthog.py",
]
transform = "adapt"

[[upstream.map]]
capability = "prompt_caching"
code = [
  "litellm/llms/anthropic/prompt_cache_*.py",
  "litellm/llms/vertex_ai/context_caching/**",
]
tests = ["tests/unit/llms/anthropic/test_anthropic_prompt_cache_*.py"]
local = []
transform = "adapt"

[[upstream.map]]
capability = "embeddings"
code = ["litellm/llms/openai/embeddings/**"]
tests = ["tests/unit/llms/openai/embeddings/**"]
local = []
transform = "adapt"

[[upstream.map]]
capability = "openai_responses"
code = ["litellm/llms/openai/responses/**"]
tests = ["tests/unit/llms/openai/responses/**"]
local = []
transform = "adapt"

[[upstream.map]]
capability = "gemini_transcription"
code = ["litellm/llms/gemini/audio_transcription/**"]
tests = ["tests/unit/llms/gemini/audio_transcription/**"]
local = []
transform = "adapt"

[[upstream.data]]
upstream = "model_prices_and_context_window.json"
local = "data/model_prices_and_context_window.json"
validate = "python3 .knork/literllm/tools/prices.py --check"

[[upstream]]
id = "openai-api"
roles = ["spec"]
kind = "docs"
url = "https://platform.openai.com/docs/changelog"
license = "NOASSERTION"
precedence = 1

[[upstream]]
id = "anthropic-api"
roles = ["spec"]
kind = "docs"
url = "https://platform.claude.com/docs/en/release-notes/overview"
license = "NOASSERTION"
precedence = 1

[[upstream]]
id = "gemini-api"
roles = ["spec"]
kind = "docs"
url = "https://ai.google.dev/gemini-api/docs/changelog"
license = "CC-BY-4.0"
precedence = 1

[[upstream]]
id = "deepgram-api"
roles = ["spec"]
kind = "docs"
url = "https://developers.deepgram.com/changelog"
license = "NOASSERTION"
precedence = 1

[verify]
level = "wire"
oracle = ["ported-tests", "differential"]
oracle_isolated = true

[policy]
preset = "balanced"

[policy.limits]
max_auto_lines = 80
max_run_usd = 5
lag_days = { security = 2, bugfix = 30 }

[cadence]
schedule = "monthly"
review = ["@mahmoud"]

[meta]
model = "anthropic/claude-fable-5-2"
reviewer = "@mahmoud"
```
