"""Ported from litellm 1.113.3 tests/unit/litellm_core_utils/llm_cost_calc/test_utils.py.

Upstream registers a price row with ``litellm.register_model`` and prices the
response with ``completion_cost(..., service_tier=...)``. literllm accepts no
custom rows (D6), so the rows go into ``literllm.model_cost`` for the test and the
response is priced by ``cost.response_cost``, which is what fills
``_hidden_params["response_cost"]`` for a call that sent ``service_tier``.
"""

from types import MappingProxyType

import pytest

import literllm
from literllm import cost as _cost
from literllm.types import ModelResponse, Usage

TIER_MODEL = "tier-priced-test-model"
TIER_ROW = MappingProxyType(
    {
        "input_cost_per_token": 4e-06,
        "output_cost_per_token": 8e-06,
        "cache_read_input_token_cost": 1e-06,
        "input_cost_per_token_flex": 1e-06,
        "output_cost_per_token_flex": 2e-06,
        "cache_read_input_token_cost_flex": 2.5e-07,
        "input_cost_per_token_balanced": 2e-06,
        "output_cost_per_token_balanced": 4e-06,
        "cache_read_input_token_cost_balanced": 5e-07,
    }
)
PROMPT_TOKENS = 1000
CACHED_TOKENS = 200
COMPLETION_TOKENS = 500
AUDIO_TIER_MODEL = "tier-priced-gemini-audio-test-model"
AUDIO_TIER_ROW = MappingProxyType(
    {
        "input_cost_per_token": 4e-06,
        "output_cost_per_token": 8e-06,
        "cache_read_input_token_cost": 1e-06,
        "input_cost_per_audio_token": 3e-06,
        "cache_read_input_audio_token_cost": 2e-06,
        "input_cost_per_audio_token_flex": 1e-06,
        "input_cost_per_audio_token_priority": 2e-06,
        "cache_read_input_audio_token_cost_flex": 4e-07,
        "cache_read_input_audio_token_cost_priority": 8e-07,
    }
)
LONG_CONTEXT_TIER_MODEL = "long-context-tier-priced-test-model"
LONG_CONTEXT_TIER_ROW = MappingProxyType(
    {
        "input_cost_per_token": 4e-06,
        "output_cost_per_token": 8e-06,
        "input_cost_per_token_ultrafast": 1e-05,
        "output_cost_per_token_ultrafast": 2e-05,
        "input_cost_per_token_above_272k_tokens_ultrafast": 5e-05,
        "output_cost_per_token_above_272k_tokens_ultrafast": 6e-05,
    }
)


def _register(monkeypatch, model, row):
    monkeypatch.setitem(literllm.model_cost, model, row)


def _cost_of(response, provider, model, service_tier):
    return _cost.response_cost(response, provider=provider, model=model, service_tier=service_tier)


def test_completion_cost_bills_flex_image_output_tokens_at_the_flex_image_rate(monkeypatch):
    model = "gemini-synthetic-flex-image-output"
    _register(
        monkeypatch,
        model,
        {
            "litellm_provider": "gemini",
            "mode": "image_generation",
            "input_cost_per_token": 6e-06,
            "output_cost_per_token": 10e-06,
            "output_cost_per_image_token": 40e-06,
            "input_cost_per_token_flex": 3e-06,
            "output_cost_per_token_flex": 5e-06,
            "output_cost_per_image_token_flex": 20e-06,
        },
    )
    response = ModelResponse(
        model=model,
        usage=Usage(
            prompt_tokens=13,
            completion_tokens=1299,
            total_tokens=1312,
            completion_tokens_details={"text_tokens": 9, "image_tokens": 1290},
        ),
    )
    assert _cost_of(response, "gemini", model, "flex") == pytest.approx(13 * 3e-06 + 9 * 5e-06 + 1290 * 20e-06)


def _cost_at(prices, column_suffix):
    return (
        (PROMPT_TOKENS - CACHED_TOKENS) * prices[f"input_cost_per_token{column_suffix}"]
        + CACHED_TOKENS * prices[f"cache_read_input_token_cost{column_suffix}"]
        + COMPLETION_TOKENS * prices[f"output_cost_per_token{column_suffix}"]
    )


@pytest.mark.parametrize(
    ("service_tier", "column_suffix"),
    [
        pytest.param(None, "", id="no-tier-bills-base"),
        pytest.param("auto", "", id="auto-bills-base"),
        pytest.param("default", "", id="default-bills-base"),
        pytest.param("priority", "", id="tier-without-columns-bills-base"),
        pytest.param("flex", "_flex", id="flex"),
        pytest.param("balanced", "_balanced", id="balanced"),
        pytest.param("BALANCED", "_balanced", id="balanced-any-case"),
    ],
)
def test_completion_cost_bills_the_price_columns_of_the_service_tier(monkeypatch, service_tier, column_suffix):
    _register(monkeypatch, TIER_MODEL, {"litellm_provider": "openai", "mode": "chat", **TIER_ROW})
    response = ModelResponse(
        model=TIER_MODEL,
        usage=Usage(
            prompt_tokens=PROMPT_TOKENS,
            completion_tokens=COMPLETION_TOKENS,
            total_tokens=PROMPT_TOKENS + COMPLETION_TOKENS,
            prompt_tokens_details={"cached_tokens": CACHED_TOKENS},
        ),
    )
    assert _cost_of(response, "openai", TIER_MODEL, service_tier) == pytest.approx(_cost_at(TIER_ROW, column_suffix))


@pytest.mark.parametrize(
    ("service_tier", "audio_rate_key", "cache_audio_rate_key"),
    (
        pytest.param("flex", "input_cost_per_audio_token_flex", "cache_read_input_audio_token_cost_flex"),
        pytest.param("priority", "input_cost_per_audio_token_priority", "cache_read_input_audio_token_cost_priority"),
    ),
)
def test_gemini_audio_and_cached_audio_use_service_tier_rates(
    monkeypatch, service_tier, audio_rate_key, cache_audio_rate_key
):
    _register(monkeypatch, AUDIO_TIER_MODEL, {"litellm_provider": "gemini", "mode": "chat", **AUDIO_TIER_ROW})
    usage = Usage(
        prompt_tokens=40,
        completion_tokens=0,
        total_tokens=40,
        prompt_tokens_details={
            "text_tokens": 20,
            "audio_tokens": 20,
            "cached_tokens": 10,
            "cached_tokens_details": {"audio_tokens": 10},
        },
    )
    response = ModelResponse(model=AUDIO_TIER_MODEL, usage=usage)
    expected = (
        20 * AUDIO_TIER_ROW["input_cost_per_token"]
        + 10 * AUDIO_TIER_ROW[audio_rate_key]
        + 10 * AUDIO_TIER_ROW[cache_audio_rate_key]
    )
    assert _cost_of(response, "gemini", AUDIO_TIER_MODEL, service_tier) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("service_tier", "prompt_tokens", "input_rate", "output_rate"),
    (
        pytest.param("ultrafast", 300_000, 5e-05, 6e-05, id="long-ultrafast"),
        pytest.param(None, 300_000, 4e-06, 8e-06, id="long-standard"),
        pytest.param("ultrafast", 1_000, 1e-05, 2e-05, id="short-ultrafast"),
        pytest.param("priority", 300_000, 4e-06, 8e-06, id="long-priority-falls-back"),
    ),
)
def test_completion_cost_uses_only_the_request_tiers_long_context_rates(
    monkeypatch, service_tier, prompt_tokens, input_rate, output_rate
):
    _register(
        monkeypatch, LONG_CONTEXT_TIER_MODEL, {"litellm_provider": "openai", "mode": "chat", **LONG_CONTEXT_TIER_ROW}
    )
    completion_tokens = 100
    response = ModelResponse(
        model=LONG_CONTEXT_TIER_MODEL,
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )
    assert _cost_of(response, "openai", LONG_CONTEXT_TIER_MODEL, service_tier) == pytest.approx(
        prompt_tokens * input_rate + completion_tokens * output_rate
    )
