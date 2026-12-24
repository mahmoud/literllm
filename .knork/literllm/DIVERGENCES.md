# literllm divergences

## D1 (omit): four providers only
- Stance: keep
- Decided: 2026-12-18 @mahmoud
- Why: OpenAI, Anthropic, Gemini on Google AI Studio and Deepgram are built, for chat, transcription
  and image generation. No other provider or endpoint (text completion, speech, batch...), no Vertex
  AI auth, no proxy, router, caching, guardrails or Rust bridge: that is where litellm's size and
  import cost are.
- Paths: src/literllm/providers/**
- Test: tests/test_surface.py::test_other_providers_are_refused_before_any_request
- Checked: c2534a8c84e3

## D2 (design): OpenAI over httpx, not the openai SDK
- Stance: keep
- Decided: 2026-12-18 @mahmoud
- Why: The SDK loads 824 modules on import. literllm sends the same JSON itself; it adds no
  `x-stainless-*` headers and never retries.
- Paths: src/literllm/providers/openai.py, src/literllm/_http.py
- Test: tests/test_http.py::test_status_mapping_sends_once
- Checked: c2534a8c84e3

## D3 (design): own exception classes under litellm's names
- Stance: keep
- Decided: 2026-12-18 @mahmoud
- Why: Same class names, `status_code`, `message`, `llm_provider` and `model`; they do not subclass
  the openai SDK's exceptions, which literllm does not install.
- Paths: src/literllm/exceptions.py
- Test: tests/differential/test_chat.py::test_c12_status
- Checked: e4e79adc5f08

## D4 (design): response objects are plain classes
- Stance: keep
- Decided: 2026-12-18 @mahmoud
- Why: Attribute access, `[]`, `get`, `model_dump()` and iteration (`dict(obj)` keeps nested
  objects) as on litellm's pydantic models, without pydantic.
- Paths: src/literllm/types.py
- Test: tests/test_types.py::test_model_response_from_dicts
- Checked: c2534a8c84e3

## D5 (fix): nothing over the network at import
- Stance: keep
- Decided: 2026-12-18 @mahmoud
- Why: litellm fetches its price map at import unless an environment variable stops it. literllm
  bundles the map filtered to four providers and reads it on first use.
- Paths: src/literllm/_models.py, src/literllm/model_prices.json
- Test: tests/test_surface.py::test_import_loads_no_provider_code_or_price_map
- Checked: c2534a8c84e3

## D6 (omit): a fixed keyword list
- Stance: keep
- Decided: 2026-12-18 @mahmoud
- Why: `completion` takes the keywords listed in the scope doc. No `**kwargs` passthrough to the
  request body, no `drop_params`, `num_retries`, `fallbacks` or `mock_response`.
- Paths: src/literllm/chat.py
- Test: tests/test_surface.py::test_completion_refuses_keywords_outside_the_list
- Checked: c2534a8c84e3

## D7 (omit): one callbacks list, four hooks, PostHog only
- Stance: keep
- Decided: 2026-12-18 @mahmoud
- Why: `literllm.callbacks` and the success and failure hooks, sync and async. No `success_callback`
  or `failure_callback` lists, no per-request credentials, no other vendor logger.
- Paths: src/literllm/_callbacks.py, src/literllm/integrations/**
- Test: tests/differential/test_callbacks.py::test_k4_posthog
- Checked: e4e79adc5f08

## D8 (design): get_supported_openai_params lists what literllm maps
- Stance: keep
- Decided: 2026-12-18 @mahmoud
- Why: The list is a subset of litellm's for the same model; `temperature` is in it exactly when
  litellm lists it.
- Paths: src/literllm/_models.py
- Test: tests/differential/test_pricing_limits.py::test_l2_supported_params_chat
- Checked: c2534a8c84e3

## D9 (fix): an unmapped model costs None, not the reply model's price
- Stance: keep
- Decided: 2026-12-18 @mahmoud
- Why: litellm 1.113.3 sends an unmapped model to the provider and then prices the call from the
  `model` field of the reply, which can be a different, mapped model. literllm sends the call the
  same way and prices the model that was asked for: `_hidden_params["response_cost"]` is `None`
  when that model is not in the price map.
- Paths: src/literllm/cost.py
- Test: tests/differential/test_chat.py::test_c19_unmapped_model
- Checked: e4e79adc5f08

## D10 (design): a missing key raises AuthenticationError before any request
- Stance: keep
- Decided: 2026-12-18 @mahmoud
- Why: Neither library sends a request without a key, but litellm raises InternalServerError for
  OpenAI and APIConnectionError for Gemini (AuthenticationError only for Anthropic). literllm raises
  AuthenticationError (401) naming the environment variable, for every provider.
- Paths: src/literllm/providers/__init__.py
- Test: tests/differential/test_chat.py::test_c20_missing_key
- Checked: e4e79adc5f08

## D11 (omit): no llm_api_timing_windows property in PostHog events
- Stance: undecided
- Proposed: keep (litellm's PostHog logger forwards its own request-timing metadata as a custom
  event property; it is litellm plumbing, not part of PostHog's LLM analytics schema,
  https://posthog.com/docs/llm-analytics/manual-capture)
- Why: litellm puts `llm_api_timing_windows` into every call's metadata and its PostHog logger
  copies every non-internal metadata key into the event properties. literllm has no such metadata,
  so its events lack that property; everything else in the batch body matches.
- Paths: src/literllm/integrations/posthog.py
- Test: tests/differential/test_callbacks.py::test_k4_posthog
- Checked: e4e79adc5f08

## D12 (fix): transcription errors map to litellm's exception classes
- Stance: undecided
- Proposed: keep (chat and image errors map to litellm's classes on every provider; litellm
  1.113.3 leaves transcription errors unmapped, which looks like an omission, not a design)
- Why: For a transcription error status litellm raises its raw `DeepgramException` (Deepgram) or the
  openai SDK's own exception (OpenAI), neither of which is a litellm exception class, and neither
  carries the provider or model. literllm raises the class the status maps to
  (AuthenticationError, RateLimitError, ServiceUnavailableError...) with `llm_provider` and `model`
  set.
- Paths: src/literllm/audio.py, src/literllm/providers/deepgram.py, src/literllm/_http.py
- Test: tests/differential/test_stt.py::test_s6_status
- Checked: e4e79adc5f08

## D13 (fix): an unreachable server raises APIConnectionError on every provider
- Stance: undecided
- Proposed: keep (litellm raises APIConnectionError for the same failure on Gemini; on OpenAI and
  Anthropic the SDK-style connection error reaches litellm's status-500 mapping)
- Why: When the base URL refuses the connection, litellm 1.113.3 raises InternalServerError
  (status 500) for OpenAI and Anthropic. literllm raises APIConnectionError, as it does for Gemini.
- Paths: src/literllm/_http.py
- Test: tests/differential/test_chat.py::test_c13_timeout_and_connection
- Checked: e4e79adc5f08

## D14 (omit): no tokenizer; counts the provider did not report are not estimated
- Stance: keep
- Decided: 2026-12-19 @mahmoud
- Why: Where a reply or stream lacks a count, litellm estimates it with tiktoken: prompt and
  completion tokens of a stream with no usage chunk, Anthropic reasoning tokens when the reply
  carries thinking text but no `thinking_tokens`, the prompt billed for an OpenAI output-limit 400.
  literllm reports what the provider sent: 0 or None where it sent nothing.
- Paths: src/literllm/_stream.py, src/literllm/providers/**
- Test: none: no estimate is made
- Checked: c2534a8c84e3

## D15 (design): a mid-stream provider error raises the mapped class
- Stance: undecided
- Proposed: keep (literllm has no router, so litellm's fallback-oriented wrapper has nothing to
  trigger; literllm raises the class the provider's error maps to, as for a non-streamed call)
- Why: For an error event inside a 200 stream litellm raises MidStreamFallbackError, a
  ServiceUnavailableError subclass (on Gemini with `llm_provider="vertex_ai_beta"`). literllm raises
  the class the error maps to (InternalServerError, RateLimitError...) with the provider's name.
- Paths: src/literllm/providers/anthropic.py, src/literllm/providers/gemini.py
- Test: none: no corpus case streams an error event
- Checked: c2534a8c84e3

## D16 (omit): media URLs litellm would download are refused
- Stance: keep
- Decided: 2026-12-19 @mahmoud
- Why: Where litellm fetches a URL itself and inlines the bytes before calling the provider,
  literllm raises BadRequestError before sending anything: an http:// image on Anthropic; a
  `file_id` that is an http(s) or www. URL in a user or tool turn on OpenAI; on Gemini (AI Studio),
  an image_url, file_id or url-source block that is not a Files API or YouTube URI, and any other
  http(s) media URL whose type litellm cannot tell from its extension. URLs litellm passes through
  for the provider to fetch (Anthropic and OpenAI https images, Gemini Files API, YouTube and typed
  https video URLs) go through identically. One call, one request: literllm makes no outbound
  fetch on the caller's behalf.
- Revisit: a caller needs remote media without inlining it themselves.
- Paths: src/literllm/providers/anthropic.py, src/literllm/providers/openai.py, src/literllm/providers/gemini.py
- Test: tests/differential/test_media_urls.py::test_url_litellm_downloads_is_refused
- Checked: c2534a8c84e3

## D17 (omit): one request per image call; Gemini n > 1 is refused
- Stance: undecided
- Proposed: keep (one call, one request, as everywhere else in literllm; a caller wanting n images
  can make n calls)
- Why: For a Gemini image model litellm splits `n` > 1 into n separate requests and merges the
  replies. literllm raises UnsupportedParamsError for `n` > 1 on Gemini image models.
- Paths: src/literllm/providers/gemini.py
- Test: none: no corpus case asks for n > 1
- Checked: c2534a8c84e3

## D18 (omit): no request-time pricing
- Stance: undecided
- Proposed: keep (none of the four providers' chat or transcription models in the map is priced by
  request time alone; transcription is priced by the audio duration the provider reports)
- Why: For a model priced per second with no audio duration, litellm bills the request's wall-clock
  time (`response_time_ms`). literllm does not time requests for pricing and bills 0.
- Paths: src/literllm/cost.py
- Test: none: no request time is measured
- Checked: e4e79adc5f08

## D19 (fix): the requested model is priced, not the reply's model
- Stance: undecided
- Proposed: keep (the caller chose and is billed for the requested model's tier; this is the same
  rule as D9, applied to mapped models)
- Why: When the reply names a different model and both are in the price map, litellm prices the
  reply's model; literllm prices the model the caller asked for.
- Paths: src/literllm/cost.py
- Test: none: no corpus case returns a different priced model
- Checked: e4e79adc5f08

## D20 (omit): no Gemini long-decode continuation
- Stance: undecided
- Proposed: keep (one call, one request; a caller can continue with the returned token itself)
- Why: When Gemini stops with finish reason `CONTINUATION` and a `continuationToken`, litellm
  resends the request with the token and stitches the hops into one response. literllm returns the
  first hop as Gemini sent it.
- Paths: src/literllm/providers/gemini.py
- Test: none: no continuation request is sent
- Checked: c2534a8c84e3

## D21 (fix): a Gemini function call without args is sent back as null arguments
- Stance: undecided
- Proposed: keep (litellm raises KeyError on such a reply, which is a crash, not a mapping)
- Why: A Gemini `functionCall` part with no `args` key makes litellm raise KeyError while parsing
  the reply. literllm returns the tool call with arguments `"null"`.
- Paths: src/literllm/providers/gemini.py
- Test: none: no corpus case sends a function call without args
- Checked: c2534a8c84e3

## D22 (omit): no off-peak or tiered_pricing price rules
- Stance: keep
- Decided: 2026-12-19 @mahmoud
- Why: litellm prices rows that carry `off_peak_pricing` windows or a `tiered_pricing` table by
  those rules. literllm's cost port reads neither, so a row using them would be priced at its
  standard rates.
- Paths: src/literllm/cost.py
- Test: none: no bundled row uses the rules
- Checked: 20b07ac8e02a
