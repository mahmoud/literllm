"""Ports of litellm 1.113.3 ``tests/unit/test_cost_calculator.py`` for the four providers.

litellm's ``completion_cost(completion_response, model=, custom_llm_provider=,
optional_params=)`` is reached through ``literllm.cost.response_cost``, the
function that fills ``_hidden_params["response_cost"]``; ``register_model`` is a
``monkeypatch.setitem`` on ``literllm.model_cost``.
"""

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

import literllm
from literllm import ModelResponse, TranscriptionResponse, Usage, completion_cost, cost_per_token
from literllm.cost import _billable_tier, _transcription_duration, response_cost
from literllm.providers.anthropic import _usage as anthropic_usage

PRIORITY_ROW = {
    "input_cost_per_token": 3e-6,
    "output_cost_per_token": 15e-6,
    "input_cost_per_token_priority": 6e-6,
    "output_cost_per_token_priority": 30e-6,
    "litellm_provider": "anthropic",
    "max_tokens": 8192,
}


def _register(monkeypatch, model, row):
    monkeypatch.setitem(literllm.model_cost, model, row)


def _info(model, provider):
    cost = literllm.model_cost
    return cost.get(f"{provider}/{model}") or cost[model]




def test_cost_per_token_duplicate_openai_prefix_matches_model_cost():
    prompt_usd, completion_usd = cost_per_token(
        model="openai/openai/gpt-5.5", prompt_tokens=100, completion_tokens=50, custom_llm_provider="openai"
    )
    assert prompt_usd + completion_usd > 0


def test_cost_per_token_non_string_model_does_not_hang():
    result = {}

    def _run():
        try:
            cost_per_token(model=object(), prompt_tokens=10, completion_tokens=5, custom_llm_provider="anthropic")
            result["status"] = "returned"
        except Exception:
            result["status"] = "raised"

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    worker.join(timeout=10)
    assert not worker.is_alive()
    assert result.get("status") in ("returned", "raised")


def test_completion_cost_bills_requested_model_when_response_row_has_no_rates(monkeypatch):
    _register(
        monkeypatch,
        "openai/sol-requested-test",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 3e-6, "output_cost_per_token": 7e-6},
    )
    _register(
        monkeypatch,
        "openai/sol-served-snapshot-test",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": None, "output_cost_per_token": None},
    )
    usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    cost = response_cost(
        ModelResponse(model="sol-served-snapshot-test", choices=[], usage=usage),
        provider="openai",
        model="openai/sol-requested-test",
    )
    assert cost == pytest.approx(1000 * 3e-6 + 500 * 7e-6)


def _flex_pair(response_tier=None, usage_tier=None):
    usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    if usage_tier:
        usage.service_tier = usage_tier
    response = ModelResponse(usage=usage, model="gpt-5-nano")
    if response_tier:
        response.service_tier = response_tier
    return response


def test_completion_cost_extracts_service_tier_from_response():
    flex = response_cost(_flex_pair(response_tier="flex"), provider="openai", model="gpt-5-nano")
    standard = response_cost(_flex_pair(), provider="openai", model="gpt-5-nano")
    assert flex > 0 and standard > 0 and flex < standard
    assert 0.45 <= flex / standard <= 0.55


def test_completion_cost_extracts_service_tier_from_usage():
    flex = response_cost(_flex_pair(usage_tier="flex"), provider="openai", model="gpt-5-nano")
    standard = response_cost(_flex_pair(), provider="openai", model="gpt-5-nano")
    assert flex > 0 and standard > 0 and flex < standard
    assert 0.45 <= flex / standard <= 0.55


def test_completion_cost_service_tier_priority():
    response = _flex_pair(response_tier="priority", usage_tier="flex")
    from_params = response_cost(response, provider="openai", model="gpt-5-nano", service_tier="flex")
    served_priority = response_cost(response, provider="openai", model="gpt-5-nano")
    from_usage = response_cost(_flex_pair(usage_tier="flex"), provider="openai", model="gpt-5-nano")
    assert from_params > 0
    assert from_usage > 0
    assert from_params == pytest.approx(served_priority)










def test_completion_cost_non_string_usage_service_tier_prices_standard(monkeypatch):
    model = "claude-test-usage-non-string-tier-cost-model"
    _register(monkeypatch, model, PRIORITY_ROW)
    usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500, service_tier={"name": "priority"})
    cost = response_cost(ModelResponse(usage=usage, model=model), provider="anthropic", model=model)
    assert cost == pytest.approx(1000 * 3e-6 + 500 * 15e-6)


def test_anthropic_cost_per_token_prices_cache_at_served_tier_with_multiplier(monkeypatch):
    model = "claude-test-priority-cache-fast-model"
    _register(
        monkeypatch,
        model,
        {
            **PRIORITY_ROW,
            "cache_read_input_token_cost": 0.3e-6,
            "cache_read_input_token_cost_priority": 0.6e-6,
            "provider_specific_entry": {"fast": 2.0},
        },
    )
    usage = Usage(
        prompt_tokens=1000, completion_tokens=500, total_tokens=1500, prompt_tokens_details={"cached_tokens": 200}
    )
    usage.speed = "fast"
    prompt_cost, completion_cost_ = cost_per_token(
        model, custom_llm_provider="anthropic", usage_object=usage, service_tier="priority"
    )
    assert prompt_cost == pytest.approx(((1000 - 200) * 6e-6 + 200 * 0.6e-6) * 2)
    assert completion_cost_ == pytest.approx(500 * 30e-6 * 2)


@pytest.mark.parametrize("model", ["claude-sonnet-4-6", "claude-mythos-5", "claude-mythos-preview"])
def test_anthropic_us_data_residency_uplift_on_claude_4_6_and_later_models(model):
    def make_usage():
        return Usage(prompt_tokens=1_000, completion_tokens=100, total_tokens=1_100)

    base_prompt, base_completion = cost_per_token(model, custom_llm_provider="anthropic", usage_object=make_usage())
    geo_usage = make_usage()
    geo_usage.inference_geo = "us"
    geo_prompt, geo_completion = cost_per_token(model, custom_llm_provider="anthropic", usage_object=geo_usage)
    assert base_prompt > 0
    assert geo_prompt == pytest.approx(base_prompt * 1.1)
    assert geo_completion == pytest.approx(base_completion * 1.1)


def test_gemini_25_explicit_caching_cost_direct_usage():
    info = _info("gemini-2.5-pro", "gemini")
    usage = Usage(
        completion_tokens=2522,
        prompt_tokens=42001,
        total_tokens=44523,
        completion_tokens_details={"reasoning_tokens": 1908, "text_tokens": 614},
        prompt_tokens_details={"cached_tokens": 40938, "text_tokens": 1063},
    )
    input_cost, output_cost = cost_per_token(
        "gemini/gemini-2.5-pro", custom_llm_provider="gemini", usage_object=usage
    )
    total = input_cost + output_cost
    assert info["input_cost_per_token"] * 42001 + info["output_cost_per_token"] * 2522 > total
    expected = (
        info["input_cost_per_token"] * 1063
        + info["cache_read_input_token_cost"] * 40938
        + info["output_cost_per_token"] * 2522
    )
    assert expected == total


@pytest.mark.parametrize(
    ("audio_seconds", "expected_cost"),
    [(60.0, (1.2, 0.0))],
    ids=["audio_length_bills_audio_seconds"],
)
def test_cost_per_token_bills_transcription_second_rates(monkeypatch, audio_seconds, expected_cost):
    # The "no_audio_length_bills_request_time" row is dropped: literllm times no
    # request, so it has no wall-clock duration to bill.
    model = "test-transcription-per-second"
    _register(
        monkeypatch, model, {"input_cost_per_second": 0.02, "litellm_provider": "deepgram", "mode": "audio_transcription"}
    )
    assert cost_per_token(
        model=model, custom_llm_provider="deepgram", audio_transcription_file_duration=audio_seconds
    ) == pytest.approx(expected_cost)


def test_cost_per_token_ignores_cost_per_second_when_token_pricing_is_set(monkeypatch):
    model = "test-token-and-per-second-pricing-model"
    _register(
        monkeypatch,
        model,
        {
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 2e-6,
            "cost_per_second": 0.02,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )
    prompt, completion = cost_per_token(model=model, custom_llm_provider="openai", prompt_tokens=10, completion_tokens=20)
    assert prompt == pytest.approx(10 * 1e-6)
    assert completion == pytest.approx(20 * 2e-6)


@pytest.mark.parametrize("mode", ["audio_speech", "video_generation", "realtime"])
def test_cost_per_token_leaves_media_second_rates_to_their_dedicated_paths(monkeypatch, mode):
    model = f"test-media-per-second-{mode}"
    _register(
        monkeypatch,
        model,
        {"input_cost_per_second": 0.02, "output_cost_per_second": 0.4, "litellm_provider": "openai", "mode": mode},
    )
    assert cost_per_token(model=model, custom_llm_provider="openai") == (0.0, 0.0)


@pytest.mark.parametrize("malformed_seconds", [-1.0, float("nan"), float("inf"), 10**1000, True])
def test_transcription_ignores_invalid_provider_duration(malformed_seconds):
    response = SimpleNamespace(usage={"type": "duration", "seconds": malformed_seconds}, _hidden_params={})
    response.get = lambda key, default=None: getattr(response, key, default)
    assert _transcription_duration(response) == 0.0


def test_whisper_openai():
    transcription = TranscriptionResponse(text="Four score and seven years ago.")
    transcription.duration = 3
    transcription._hidden_params = {"model": "whisper-1", "custom_llm_provider": "openai"}
    cost = completion_cost(transcription)
    expected = round(literllm.model_cost["whisper-1"]["output_cost_per_second"] * 3, 5)
    assert round(cost, 5) == expected


@pytest.mark.parametrize(
    ("measured", "expected_seconds"),
    [({"audio_transcription_duration": 2.4}, 2.4), ({"duration": 2.4}, 2.4), ({}, 0.0)],
    ids=["measured_upload", "reply_duration", "nothing_known"],
)
def test_transcription_cost_without_provider_seconds_bills_the_measured_length(monkeypatch, measured, expected_seconds):
    # litellm's hidden ``_audio_transcription_duration`` is literllm's
    # ``_hidden_params["audio_transcription_duration"]``.
    _register(
        monkeypatch, "whisper-fake", {"input_cost_per_second": 0.01, "litellm_provider": "openai", "mode": "audio_transcription"}
    )
    transcription = TranscriptionResponse(text="What is the weather in Paris?", duration=measured.get("duration"))
    transcription._hidden_params = {"model": "whisper-fake", "custom_llm_provider": "openai"}
    if "audio_transcription_duration" in measured:
        transcription._hidden_params["audio_transcription_duration"] = measured["audio_transcription_duration"]
    cost = response_cost(transcription, provider="openai", model="openai/whisper-fake")
    assert cost == pytest.approx(0.01 * expected_seconds)


@pytest.mark.parametrize(
    ("requested", "served", "expected"),
    [
        (None, "priority", "priority"),
        ("priority", "flex", "flex"),
        ("priority", "default", None),
        ("priority", "standard", None),
        ("priority", "auto", "priority"),
        ("priority", "scale", "priority"),
        ("priority", None, "priority"),
        ("auto", None, None),
        (None, "Priority", "priority"),
        ("flex", "on_demand", "flex"),
    ],
)
def test_resolve_billable_service_tier(requested, served, expected):
    tier = _billable_tier(requested, served)
    assert (tier.lower() if isinstance(tier, str) else tier) == expected


def _served_tier_cost_model(monkeypatch):
    model = "served-tier-cost-model"
    _register(
        monkeypatch,
        model,
        {
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
            "input_cost_per_token_priority": 0.01,
            "output_cost_per_token_priority": 0.02,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )
    return model


def test_completion_cost_bills_base_when_served_default_overrides_requested_priority(monkeypatch):
    model = _served_tier_cost_model(monkeypatch)
    response = ModelResponse(model=model, usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150))
    response.service_tier = "default"
    cost = response_cost(response, provider="openai", model=model, service_tier="priority")
    assert cost == pytest.approx(100 * 0.001 + 50 * 0.002)


def test_completion_cost_bills_priority_when_served_tier_overrides_missing_request(monkeypatch):
    model = _served_tier_cost_model(monkeypatch)
    response = ModelResponse(model=model, usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150))
    response.service_tier = "priority"
    cost = response_cost(response, provider="openai", model=model)
    assert cost == pytest.approx(100 * 0.01 + 50 * 0.02)


def test_completion_cost_bills_base_when_gemini_serves_on_demand(monkeypatch):
    model = _served_tier_cost_model(monkeypatch)
    response = ModelResponse(model=model, usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150))
    response._hidden_params["provider_specific_fields"] = {"traffic_type": "ON_DEMAND"}
    cost = response_cost(response, provider="openai", model=model, service_tier="priority")
    assert cost == pytest.approx(100 * 0.001 + 50 * 0.002)


def test_cost_ft_gpt_35():
    resp = ModelResponse(
        id="chatcmpl-e41836bb-bb8b-4df2-8e70-8f3e160155ac",
        choices=[{"finish_reason": None, "index": 0, "message": {"content": "A canvas of blue", "role": "assistant"}}],
        created=1700775391,
        model="ft:gpt-3.5-turbo:my-org:custom_suffix:id",
        usage=Usage(prompt_tokens=21, completion_tokens=17, total_tokens=38),
    )
    resp._hidden_params["custom_llm_provider"] = "openai"
    cost = completion_cost(resp)
    row = literllm.model_cost["ft:gpt-3.5-turbo"]
    assert cost == row["input_cost_per_token"] * 21 + row["output_cost_per_token"] * 17


@pytest.mark.parametrize("provider", ["gemini"])
def test_gemini_completion_cost(provider):
    info = _info("gemini-3.8-flash", provider)
    calc_in, calc_out = cost_per_token(
        model="gemini-3.8-flash", prompt_tokens=128.0, completion_tokens=228.0, custom_llm_provider=provider
    )
    assert calc_in == 128.0 * info["input_cost_per_token"]
    assert calc_out == 228.0 * info["output_cost_per_token"]


def test_completion_cost_anthropic():
    input_cost, output_cost = cost_per_token(
        model="claude-haiku-4-5", prompt_tokens=21, completion_tokens=20, custom_llm_provider="anthropic"
    )
    assert input_cost > 0
    assert output_cost > 0


def _cached_response(model, usage):
    return ModelResponse(
        id="chatcmpl-3f427194-0840-4d08-b571-56bfe38a5424",
        choices=[{"finish_reason": "length", "index": 0, "message": {"content": "Hello!", "role": "assistant"}}],
        created=1725036547,
        model=model,
        usage=usage,
    )


@pytest.mark.parametrize(
    "model, custom_llm_provider", [("claude-sonnet-4-6", "anthropic"), ("claude-haiku-4-5", "anthropic")]
)
def test_completion_cost_prompt_caching(model, custom_llm_provider):
    response_1 = _cached_response(
        model,
        Usage(
            completion_tokens=10,
            prompt_tokens=114,
            total_tokens=124,
            prompt_tokens_details={"cached_tokens": 0},
            cache_creation_input_tokens=100,
            cache_read_input_tokens=0,
        ),
    )
    cost_1 = completion_cost(response_1)
    info = _info(model, custom_llm_provider)
    usage = response_1.usage
    expected = (
        (usage.prompt_tokens - usage.prompt_tokens_details.cached_tokens - usage.prompt_tokens_details.cache_creation_tokens)
        * info["input_cost_per_token"]
        + (usage.prompt_tokens_details.cached_tokens or 0) * info["cache_read_input_token_cost"]
        + 100 * info["cache_creation_input_token_cost"]
        + 10 * info["output_cost_per_token"]
    )
    assert round(expected, 5) == round(cost_1, 5)
    response_2 = _cached_response(
        model,
        Usage(
            completion_tokens=10,
            prompt_tokens=114,
            total_tokens=134,
            prompt_tokens_details={"cached_tokens": 100},
            cache_creation_input_tokens=0,
            cache_read_input_tokens=100,
        ),
    )
    assert cost_1 > completion_cost(response_2)


def test_cost_openai_prompt_caching():
    model = "gpt-4o-mini-2024-07-18"
    response_1 = _cached_response(model, Usage(completion_tokens=10, prompt_tokens=14, total_tokens=24))
    response_2 = _cached_response(
        model,
        Usage(completion_tokens=10, prompt_tokens=14, total_tokens=10, prompt_tokens_details={"cached_tokens": 14}),
    )
    cost_1 = completion_cost(response_1)
    cost_2 = completion_cost(response_2)
    assert cost_1 > cost_2
    info = _info(model, "openai")
    expected = 0 * info["input_cost_per_token"] + 10 * info["output_cost_per_token"] + 14 * info["cache_read_input_token_cost"]
    assert cost_2 == expected


@pytest.mark.parametrize("stream", [False])
def test_test_completion_cost_gpt4o_audio_output_from_model(stream):
    usage = Usage(
        completion_tokens=34,
        prompt_tokens=16,
        total_tokens=50,
        completion_tokens_details={"audio_tokens": 28, "reasoning_tokens": 0, "text_tokens": 6},
        prompt_tokens_details={"audio_tokens": 0, "cached_tokens": 0, "text_tokens": 16, "image_tokens": 0},
    )
    completion = ModelResponse(
        id="chatcmpl-AJnhcglpTV5u84s1cTxWFeIkGKAo7",
        choices=[{"finish_reason": "stop", "index": 0, "message": {"content": None, "role": "assistant"}}],
        created=1729282652,
        model="gpt-audio-1.5",
        usage=usage,
    )
    cost = completion_cost(completion)
    info = _info("gpt-audio-1.5", "openai")
    total_in = info["input_cost_per_audio_token"] * 0 + info["input_cost_per_token"] * 16
    total_out = info["output_cost_per_audio_token"] * 28 + info["output_cost_per_token"] * 6
    assert round(cost, 2) == round(total_in + total_out, 2)


def test_json_valid_model_cost_map():
    json.loads(json.dumps(literllm.model_cost))


@pytest.mark.parametrize("sync_mode", [True, False])
def test_completion_cost_hidden_params(wire, sync_mode):
    wire.reply(
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hello world"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        }
    )
    kwargs = dict(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "Hey, how's it going?"}],
        api_key="test-key",
        api_base=wire.url + "/v1",
    )
    response = literllm.completion(**kwargs) if sync_mode else asyncio.run(literllm.acompletion(**kwargs))
    assert "response_cost" in response._hidden_params
    assert isinstance(response._hidden_params["response_cost"], float)


def _register_anthropic_geo_cache_model(monkeypatch, model):
    _register(
        monkeypatch,
        model,
        {
            "input_cost_per_token": 5e-6,
            "output_cost_per_token": 25e-6,
            "cache_creation_input_token_cost": 6.25e-6,
            "cache_read_input_token_cost": 0.5e-6,
            "litellm_provider": "anthropic",
            "max_tokens": 8192,
            "provider_specific_entry": {"us": 1.1, "fast": 2.0},
        },
    )


def test_anthropic_geo_multiplier_applies_to_cache_tokens(monkeypatch):
    model = "claude-test-geo-cache-model"
    _register_anthropic_geo_cache_model(monkeypatch, model)

    def make_usage():
        return Usage(
            prompt_tokens=1_000_000,
            completion_tokens=500,
            total_tokens=1_000_500,
            prompt_tokens_details={"cached_tokens": 200_000, "cache_creation_tokens": 799_800},
        )

    base_prompt, base_completion = cost_per_token(model, custom_llm_provider="anthropic", usage_object=make_usage())
    geo_usage = make_usage()
    geo_usage.inference_geo = "us"
    geo_prompt, geo_completion = cost_per_token(model, custom_llm_provider="anthropic", usage_object=geo_usage)
    expected_base_prompt = 200 * 5e-6 + 200_000 * 0.5e-6 + 799_800 * 6.25e-6
    assert base_prompt == pytest.approx(expected_base_prompt)
    assert geo_prompt == pytest.approx(expected_base_prompt * 1.1)
    assert geo_completion == pytest.approx(base_completion * 1.1)


def test_anthropic_geo_and_fast_multipliers_compose(monkeypatch):
    model = "claude-test-geo-fast-cache-model"
    _register_anthropic_geo_cache_model(monkeypatch, model)
    usage = Usage(
        prompt_tokens=10_000,
        completion_tokens=500,
        total_tokens=10_500,
        prompt_tokens_details={"cached_tokens": 2_000, "cache_creation_tokens": 6_000},
    )
    usage.inference_geo = "us"
    usage.speed = "fast"
    prompt_cost, completion_cost_ = cost_per_token(model, custom_llm_provider="anthropic", usage_object=usage)
    cache_cost = 2_000 * 0.5e-6 + 6_000 * 6.25e-6
    non_cache_cost = 2_000 * 5e-6
    assert prompt_cost == pytest.approx((non_cache_cost + cache_cost) * 2.0 * 1.1)
    assert completion_cost_ == pytest.approx(500 * 25e-6 * 2.0 * 1.1)


def test_gemini_cache_tokens_details_no_negative_values():
    from literllm.cost import _billed
    from literllm.providers.gemini import _usage_fields

    usage = Usage(
        **_usage_fields(
            {
                "usageMetadata": {
                    "promptTokenCount": 9660,
                    "candidatesTokenCount": 7,
                    "totalTokenCount": 9667,
                    "cachedContentTokenCount": 9651,
                    "promptTokensDetails": [
                        {"modality": "TEXT", "tokenCount": 9402},
                        {"modality": "IMAGE", "tokenCount": 258},
                    ],
                    "cacheTokensDetails": [
                        {"modality": "TEXT", "tokenCount": 9393},
                        {"modality": "IMAGE", "tokenCount": 258},
                    ],
                }
            }
        )
    )
    assert usage.prompt_tokens_details.text_tokens == 9402
    assert usage.prompt_tokens_details.image_tokens == 258
    assert usage.prompt_tokens_details.cached_tokens == 9651
    assert usage.prompt_tokens_details.cached_tokens_details == {"text_tokens": 9393, "image_tokens": 258}
    billed = _billed(usage)["input"]
    assert billed["text"] == 9
    assert billed["image"] == 0


def test_gemini_without_cache_tokens_details():
    from literllm.providers.gemini import _usage_fields

    usage = Usage(
        **_usage_fields(
            {
                "usageMetadata": {
                    "promptTokenCount": 264,
                    "candidatesTokenCount": 15,
                    "totalTokenCount": 279,
                    "promptTokensDetails": [
                        {"modality": "TEXT", "tokenCount": 6},
                        {"modality": "IMAGE", "tokenCount": 258},
                    ],
                }
            }
        )
    )
    assert usage.prompt_tokens_details.text_tokens == 6
    assert usage.prompt_tokens_details.image_tokens == 258


@pytest.mark.parametrize(
    ("model", "provider"),
    [("gpt-image-2.6-sunburst", "openai"), ("gemini-3.1-flash-lite-image", "gemini")],
)
def test_image_cost_records_the_input_and_output_costs(model, provider):
    from literllm import ImageResponse

    usage = {
        "input_tokens": 12,
        "input_tokens_details": {"text_tokens": 12, "image_tokens": 0},
        "output_tokens": 345,
        "total_tokens": 357,
    }
    response = ImageResponse(created=1000, data=[{"b64_json": "aW1hZ2U="}], usage=usage)
    prices = literllm.model_cost[model if provider == "openai" else f"{provider}/{model}"]
    expected = 12 * prices["input_cost_per_token"] + 345 * prices["output_cost_per_image_token"]
    assert response_cost(response, provider=provider, model=model) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("model", "measured"),
    [
        ("whisper-fake", {}),
        ("whisper-fake", {"audio_transcription_duration": 2.4}),
        ("whisper-fake", {"duration": 2.4}),
        ("gpt-fake-transcribe", {"audio_transcription_duration": 2.4}),
    ],
    ids=["unmeasured_upload", "measured_upload", "verbose_json_duration", "gpt_transcribe_model"],
)
def test_transcription_cost_bills_the_seconds_the_provider_billed(monkeypatch, model, measured):
    _register(monkeypatch, model, {"input_cost_per_second": 0.01, "litellm_provider": "openai", "mode": "audio_transcription"})
    transcription = TranscriptionResponse(
        text="What is the weather in Paris?", usage={"type": "duration", "seconds": 3}, duration=measured.get("duration")
    )
    transcription._hidden_params = {"model": model, "custom_llm_provider": "openai"}
    if "audio_transcription_duration" in measured:
        transcription._hidden_params["audio_transcription_duration"] = measured["audio_transcription_duration"]
    assert response_cost(transcription, provider="openai", model=f"openai/{model}") == pytest.approx(0.01 * 3)


def test_transcription_usage_cost_returns_zero_for_unknown_type():
    for usage in ({"type": "future_billing_type"}, {}):
        transcription = TranscriptionResponse(text="x", usage=usage)
        assert response_cost(transcription, provider="openai", model="whisper-1") == 0.0


@pytest.mark.parametrize("async_mode", [False, True])
def test_failure_completion_cost_reaches_failure_callback(wire, monkeypatch, async_mode):
    seen = {}

    class ResponseCostCapture(literllm.CustomLogger):
        def log_failure_event(self, kwargs, response_obj, start_time, end_time):
            seen["cost"] = float(kwargs["response_cost"])

        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            seen["cost"] = float(kwargs["response_cost"])

    monkeypatch.setattr(literllm, "callbacks", [ResponseCostCapture()])
    wire.reply(status=500, json={"error": {"message": "scripted failure", "type": "server_error"}})
    kwargs = dict(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "fail"}],
        api_key="test-key",
        api_base=wire.url + "/v1",
    )
    with pytest.raises(literllm.InternalServerError):
        if async_mode:
            asyncio.run(literllm.acompletion(**kwargs))
        else:
            literllm.completion(**kwargs)
    assert seen["cost"] == 0.0


def test_usage_without_cached_tokens_details_omits_key():
    usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15, prompt_tokens_details={"text_tokens": 10})
    dumped = usage.prompt_tokens_details.model_dump()
    assert "cached_tokens_details" not in dumped
    assert "cached_tokens_details" not in json.dumps(dumped)


def _anthropic_response(model, served_tier, **response_fields):
    usage = anthropic_usage(
        {"input_tokens": 1000, "output_tokens": 500, "service_tier": served_tier}, reasoning_content=None
    )
    return ModelResponse(usage=usage, model=model, **response_fields)


def test_completion_cost_service_tier_for_anthropic(monkeypatch):
    model = "claude-test-service-tier-cost-model"
    _register(monkeypatch, model, PRIORITY_ROW)
    standard = response_cost(_anthropic_response(model, "standard"), provider="anthropic", model=model)
    priority = response_cost(_anthropic_response(model, "priority"), provider="anthropic", model=model)
    assert standard == pytest.approx(1000 * 3e-6 + 500 * 15e-6)
    assert priority == pytest.approx(2 * standard)


def test_completion_cost_anthropic_auto_tier_uses_served_priority_rate(monkeypatch):
    model = "claude-test-auto-tier-cost-model"
    _register(monkeypatch, model, PRIORITY_ROW)
    cost = response_cost(
        _anthropic_response(model, "priority"), provider="anthropic", model=model, service_tier="auto"
    )
    assert cost == pytest.approx(1000 * 6e-6 + 500 * 30e-6)


def test_completion_cost_non_string_service_tier_defers_to_served_tier(monkeypatch):
    model = "claude-test-non-string-tier-cost-model"
    _register(monkeypatch, model, PRIORITY_ROW)
    cost = response_cost(
        _anthropic_response(model, "priority"), provider="anthropic", model=model, service_tier={"name": "auto"}
    )
    assert cost == pytest.approx(1000 * 6e-6 + 500 * 30e-6)


def test_completion_cost_non_string_response_service_tier_defers_to_served_tier(monkeypatch):
    model = "claude-test-response-non-string-tier-cost-model"
    _register(monkeypatch, model, PRIORITY_ROW)
    response = _anthropic_response(model, "priority", service_tier={"name": "priority"})
    cost = response_cost(response, provider="anthropic", model=model)
    assert cost == pytest.approx(1000 * 6e-6 + 500 * 30e-6)


# ---- Corrections after the triage audit: tests first recorded not applicable.


def test_regular_path_never_bills_the_batch_tier_keys(monkeypatch):
    _register(
        monkeypatch,
        "lit-batch-tier-guard",
        {
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": 2e-6,
            "output_cost_per_token": 8e-6,
            "input_cost_per_token_batches": 1e-6,
            "output_cost_per_token_batches": 4e-6,
            "input_cost_per_token_above_272k_tokens_batches": 5e-6,
            "output_cost_per_token_above_272k_tokens_batches": 9e-6,
        },
    )

    prompt_cost, completion_cost_usd = cost_per_token(
        model="lit-batch-tier-guard", custom_llm_provider="openai", prompt_tokens=300_035, completion_tokens=64
    )

    assert prompt_cost == pytest.approx(300_035 * 2e-6)
    assert completion_cost_usd == pytest.approx(64 * 8e-6)


_BATCH_RATE_PREFIXES = (
    "input_cost_per_token",
    "output_cost_per_token",
    "cache_read_input_token_cost",
    "cache_creation_input_token_cost",
)
_OPENAI_MODELS_WITHOUT_A_LONG_CONTEXT_BATCH_PRICE = frozenset({"gpt-5.5-pro"})


@pytest.mark.parametrize("prefix", _BATCH_RATE_PREFIXES)
def test_every_openai_entry_with_a_long_context_rate_and_a_batch_rate_declares_the_batch_tier(prefix):
    undeclared = [
        name
        for name, entry in literllm.model_cost.items()
        if isinstance(entry, dict)
        and name not in _OPENAI_MODELS_WITHOUT_A_LONG_CONTEXT_BATCH_PRICE
        and entry.get("litellm_provider") == "openai"
        and entry.get(f"{prefix}_above_272k_tokens") is not None
        and entry.get(f"{prefix}_batches") is not None
        and entry.get(f"{prefix}_above_272k_tokens_batches") is None
    ]

    assert undeclared == []


@pytest.mark.parametrize(
    ("model", "provider"), [("gemini/gemini-live-2.5-flash-preview-native-audio-09-2025", "gemini")]
)
def test_gemini_live_native_audio_carries_no_cached_input_rate(model, provider):
    assert literllm.model_cost[model].get("cache_read_input_token_cost") is None

    prompt_usd, _ = cost_per_token(
        model=model,
        prompt_tokens=101_000,
        completion_tokens=0,
        custom_llm_provider=provider,
        usage_object=Usage(
            prompt_tokens=101_000,
            completion_tokens=0,
            prompt_tokens_details={"cached_tokens": 100_000},
        ),
    )
    fresh_usd, _ = cost_per_token(
        model=model,
        prompt_tokens=101_000,
        completion_tokens=0,
        custom_llm_provider=provider,
        usage_object=Usage(prompt_tokens=101_000, completion_tokens=0),
    )

    assert prompt_usd == pytest.approx(fresh_usd)
    assert prompt_usd > 0


def test_an_unpriced_provider_slug_does_not_bill_the_turn_at_zero(monkeypatch):
    response_model = "anthropic/claude-test-42161-response"
    reported_model = "claude-test-42161-unmapped"
    monkeypatch.delitem(literllm.model_cost, reported_model, raising=False)
    monkeypatch.delitem(literllm.model_cost, f"anthropic/{reported_model}", raising=False)
    _register(
        monkeypatch,
        response_model,
        {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002, "litellm_provider": "anthropic", "mode": "chat"},
    )
    response = ModelResponse(
        model=response_model,
        choices=[],
        usage=Usage(prompt_tokens=38, completion_tokens=24, total_tokens=62),
    )
    response._hidden_params["provider_response_model"] = reported_model
    response._hidden_params["custom_llm_provider"] = "anthropic"

    cost = completion_cost(response)

    assert cost == pytest.approx(38 * 0.001 + 24 * 0.002)


@pytest.mark.parametrize("model", ["gpt-4o-transcribe", "gpt-4o-mini-transcribe"])
def test_azure_transcription_without_usage_bills_only_tokens_while_openai_bills_the_measured_audio(model):
    """The OpenAI half: a transcript without usage bills its measured ten seconds of audio.
    The Azure half is out of scope (D1)."""
    transcript = TranscriptionResponse(text="Good")
    transcript._hidden_params = {
        "model": f"openai/{model}",
        "custom_llm_provider": "openai",
        "audio_transcription_duration": 10.0,
    }

    assert completion_cost(transcript) > 0


def test_completion_cost_falls_back_to_python_for_a_provider_rust_does_not_price(monkeypatch):
    """An OpenAI model prices at its row's rates."""
    row = {
        "litellm_provider": "openai",
        "mode": "chat",
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
    }
    _register(monkeypatch, "openai-probe-model", row)
    response = ModelResponse(model="openai-probe-model", usage=Usage(prompt_tokens=10, completion_tokens=5))
    response._hidden_params["custom_llm_provider"] = "openai"

    cost = completion_cost(response)

    assert cost == pytest.approx(10 * 1e-6 + 5 * 2e-6)
