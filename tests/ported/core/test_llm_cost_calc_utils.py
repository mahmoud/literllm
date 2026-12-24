"""Ported from litellm 1.113.3 tests/unit/litellm_core_utils/llm_cost_calc/test_llm_cost_calc_utils.py. Expected values are litellm's."""
# ruff: noqa
from __future__ import annotations
import json
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Final, cast

import pytest

import literllm
from literllm import cost as _cost
from literllm.types import Usage, ServerToolUse, ModelResponse, ImageResponse, ImageObject, Message, Choices


class PromptTokensDetailsWrapper(dict):
    """litellm's details wrapper: a dict literllm's ``Usage`` accepts, with attribute access."""

    def __init__(self, **kw):
        super().__init__(**kw)

    def __getattr__(self, k):
        return self.get(k)

    def __setattr__(self, k, v):
        self[k] = v


CompletionTokensDetailsWrapper = PromptTokensDetailsWrapper
ModelInfo = dict
ImageUsage = PromptTokensDetailsWrapper
ImageUsageInputTokensDetails = PromptTokensDetailsWrapper


def BilledTokenRates(**rates):
    from types import SimpleNamespace

    rates.setdefault("cache_read_input_image_token_cost", None)
    return SimpleNamespace(**rates)


def calculate_image_response_cost_from_usage(model, image_response, custom_llm_provider, model_info):
    return _cost._image_cost_from_usage(image_response, custom_llm_provider, model, model_info)


def transform_gemini_image_usage(meta):
    from literllm.providers.gemini import image_usage

    return image_usage(meta)


def get_billed_token_rates(model, custom_llm_provider, usage, service_tier=None, model_info=None, **_ignored):
    """The rates literllm's cost calculator bills ``usage`` at (litellm's ``BilledTokenRates`` fields)."""
    from types import SimpleNamespace

    entry = model_info if model_info is not None else _cost._lookup(model, custom_llm_provider)
    if entry is None:
        return None
    q = _cost._Quote(_cost._priced_row(entry), _cost._tier(service_tier), _cost._billed(usage)["prompt_tokens"])

    def rate(meter):
        return q.rate(meter) or 0.0

    return SimpleNamespace(
        input_cost_per_token=rate(_cost.TEXT_IN),
        output_cost_per_token=rate(_cost.TEXT_OUT),
        cache_read_input_token_cost=rate(_cost.CACHE_READ),
        cache_read_input_audio_token_cost=rate(_cost.CACHE_READ_KIND["audio"]),
        cache_read_input_image_token_cost=q.listed(_cost.CACHE_READ_KIND["image"]),
        cache_creation_input_token_cost=rate(_cost.CACHE_WRITE),
        cache_creation_input_token_cost_by_ttl={"1hr": rate(_cost.CACHE_WRITE_1H), "12hr": rate(_cost.CACHE_WRITE_12H)},
        output_cost_per_reasoning_token=rate(_cost.REASONING),
    )


_PATCHED_INFO = []


class _model_info:
    """Stands in for upstream's ``patch(...get_model_info, return_value=row)``: the row the next calls price from."""

    def __init__(self, row):
        self.row = row

    def __enter__(self):
        _PATCHED_INFO.append(self.row)

    def __exit__(self, *exc):
        _PATCHED_INFO.pop()


class _ModelCost:
    """``litellm.model_cost[name]`` over literllm's map, which keys Gemini rows as ``gemini/<name>``."""

    def __getitem__(self, name):
        for key in (name, "gemini/" + name):
            if key in literllm.model_cost:
                return literllm.model_cost[key]
        raise KeyError(name)

    def get(self, name, default=None):
        try:
            return self[name]
        except KeyError:
            return default

    def __setitem__(self, name, row):
        literllm.model_cost[name] = row

    def __delitem__(self, name):
        del literllm.model_cost[name]

    def __contains__(self, name):
        return self.get(name) is not None


_MC = _ModelCost()


def _get_model_info(model, custom_llm_provider):
    return _cost._info(model, custom_llm_provider)


def generic_cost_per_token(model, usage, custom_llm_provider, service_tier=None, model_info=None, **_ignored):
    if model_info is None and _PATCHED_INFO:
        model_info = _PATCHED_INFO[-1]
    return _cost._generic(model, usage, custom_llm_provider, service_tier, entry=model_info)


CachedTokensDetails = PromptTokensDetailsWrapper


class CacheCreationTokenDetails(dict):
    model_fields = {
        "ephemeral_5m_input_tokens": None,
        "ephemeral_30m_input_tokens": None,
        "ephemeral_1h_input_tokens": None,
        "ephemeral_12h_input_tokens": None,
    }

    def __getattr__(self, k):
        return self.get(k)


def calculate_cache_writing_cost(cache_creation_tokens, cache_creation_token_details, cache_creation_cost, cache_creation_cost_by_ttl):
    """The cache-write share of literllm's prompt cost for one write rate and its per-lifetime rates."""
    row = {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0, "cache_creation_input_token_cost": cache_creation_cost}
    if "1hr" in cache_creation_cost_by_ttl:
        row["cache_creation_input_token_cost_above_1hr"] = cache_creation_cost_by_ttl["1hr"]
    if "12hr" in cache_creation_cost_by_ttl:
        row["cache_creation_input_token_cost_above_12hr"] = cache_creation_cost_by_ttl["12hr"]
    ptd = {"cache_creation_tokens": cache_creation_tokens, "cache_creation_token_details": cache_creation_token_details}
    usage = Usage(prompt_tokens=cache_creation_tokens, completion_tokens=0, total_tokens=cache_creation_tokens, prompt_tokens_details=ptd)
    return _cost._calculate(row, usage)[0]


def get_web_search_requests(server_tool_use):
    return _cost._web_search_requests({"server_tool_use": server_tool_use})



def _billed_rates(
    model_info: ModelInfo,
    usage: Usage,
    service_tier: str | None = None,
    current_time: datetime | None = None,
    *,
    threshold_is_inclusive: bool = False,
) -> BilledTokenRates:
    rates: Final = get_billed_token_rates(
        model="rate-fixture",
        custom_llm_provider="xai" if threshold_is_inclusive else "openai",
        usage=usage,
        service_tier=service_tier,
        current_time=current_time,
        model_info=model_info,
    )
    assert rates is not None
    return rates


def test_generic_cost_per_token_prices_a_read_only_row() -> None:
    from types import MappingProxyType

    model_info: Final = cast(ModelInfo, MappingProxyType({"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6}))
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100)

    assert generic_cost_per_token("row-fixture", usage, "openai", model_info=model_info) == (
        pytest.approx(1000 * 1e-6),
        pytest.approx(100 * 2e-6),
    )


@pytest.mark.parametrize(
    ("custom_llm_provider", "expected_input_rate", "expected_cache_read_rate"),
    (
        pytest.param("openai", 1e-6, 1e-6, id="the-rows-own-provider"),
        # xai and fireworks_ai rows dropped: providers out of scope (D1)
    ),
)
def test_generic_cost_per_token_reads_provider_rules_from_the_calls_provider_not_the_rows(
    custom_llm_provider: str, expected_input_rate: float, expected_cache_read_rate: float
) -> None:
    model_info: Final = cast(
        ModelInfo,
        {
            "litellm_provider": "openai",
            "input_cost_per_token": 1e-6,
            "input_cost_per_token_above_200k_tokens": 3e-6,
            "output_cost_per_token": 2e-6,
        },
    )
    usage: Final = Usage(
        prompt_tokens=200_000,
        completion_tokens=0,
        total_tokens=200_000,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=50_000),
    )

    prompt_cost, _ = generic_cost_per_token("row-fixture", usage, custom_llm_provider, model_info=model_info)

    assert prompt_cost == pytest.approx(150_000 * expected_input_rate + 50_000 * expected_cache_read_rate)


def test_realtime_cached_modality_breakdown_matches_prompt_cost(_local_model_cost_map):
    model: Final = "gpt-realtime-2.1-mini"
    rates: Final = _MC[model]
    usage: Final = Usage(
        prompt_tokens=1000,
        completion_tokens=0,
        total_tokens=1000,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            text_tokens=400,
            audio_tokens=400,
            image_tokens=200,
            cached_tokens=300,
            cached_tokens_details=CachedTokensDetails(text_tokens=100, audio_tokens=150, image_tokens=50),
        ),
    )

    prompt_cost, _ = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openai")
    # the token-type breakdown assertion is dropped: litellm logs it, literllm has no such payload (D7)
    cached_cost: Final = (
        100 * rates["cache_read_input_token_cost"]
        + 150 * rates["cache_read_input_audio_token_cost"]
        + 50 * rates["cache_read_input_image_token_cost"]
    )
    uncached_cost: Final = (
        300 * rates["input_cost_per_token"]
        + 250 * rates["input_cost_per_audio_token"]
        + 150 * rates["input_cost_per_image_token"]
    )

    assert prompt_cost == pytest.approx(uncached_cost + cached_cost)


def test_image_model_bills_cached_image_tokens_at_its_cached_image_rate(_local_model_cost_map):
    model: Final = "gpt-image-2"
    rates: Final = _MC[model]
    usage: Final = Usage(
        prompt_tokens=1000,
        completion_tokens=0,
        total_tokens=1000,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            text_tokens=200,
            image_tokens=800,
            cached_tokens=600,
            cached_tokens_details=CachedTokensDetails(text_tokens=100, image_tokens=500),
        ),
    )

    prompt_cost, _ = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openai")
    cached_cost: Final = 100 * rates["cache_read_input_token_cost"] + 500 * rates["cache_read_input_image_token_cost"]
    uncached_cost: Final = 100 * rates["input_cost_per_token"] + 300 * rates["input_cost_per_image_token"]

    assert rates["cache_read_input_image_token_cost"] != rates["cache_read_input_token_cost"]
    assert prompt_cost == pytest.approx(uncached_cost + cached_cost)


@pytest.fixture
def _local_model_cost_map(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    pass


@pytest.mark.parametrize("prompt_tokens", [100, 200000, 200001])
@pytest.mark.parametrize("read_rate", [None, 0.0, 0.25e-6])
@pytest.mark.parametrize("service_tier", [None, "priority"])
def test_missing_cache_read_rate_resolves_to_input_rate(prompt_tokens, read_rate, service_tier):
    info = {
        "input_cost_per_token": 3e-6,
        "input_cost_per_token_priority": 4e-6,
        "input_cost_per_token_above_200k_tokens": 6e-6,
        "input_cost_per_token_above_200k_tokens_priority": 8e-6,
        "output_cost_per_token": 1e-6,
        "cache_read_input_token_cost": read_rate,
    }
    usage = Usage(prompt_tokens=prompt_tokens, prompt_tokens_details={"cached_tokens": 100})
    billed = _billed_rates(info, usage, service_tier=service_tier)
    prompt_cost, _ = generic_cost_per_token(
        "policy-fixture", usage, "openai", service_tier=service_tier, model_info=info
    )
    assert billed.cache_read_input_token_cost == pytest.approx(
        read_rate if read_rate is not None else billed.input_cost_per_token
    )
    assert prompt_cost == pytest.approx(
        (prompt_tokens - 100) * billed.input_cost_per_token + 100 * billed.cache_read_input_token_cost
    )


def test_reasoning_tokens_no_price_set(_local_model_cost_map):
    # Use o1 - o1-mini was deprecated/renamed; o1 has same reasoning-token semantics
    # (no separate output_cost_per_reasoning_token, so all completion tokens use output_cost_per_token)
    model = "o1"
    model_cost_map = _MC[model]
    usage = Usage(
        completion_tokens=1578,
        prompt_tokens=17,
        total_tokens=1595,
        completion_tokens_details=CompletionTokensDetailsWrapper(
            accepted_prediction_tokens=None,
            audio_tokens=None,
            reasoning_tokens=952,
            rejected_prediction_tokens=None,
            text_tokens=626,
        ),
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=None, cached_tokens=None, text_tokens=17, image_tokens=None
        ),
    )
    prompt_cost, completion_cost = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider="openai",
    )
    assert round(prompt_cost, 10) == round(
        model_cost_map["input_cost_per_token"] * usage.prompt_tokens,
        10,
    )
    expected_completion_cost = model_cost_map["output_cost_per_token"] * usage.completion_tokens
    assert round(completion_cost, 10) == round(
        expected_completion_cost,
        10,
    )


def test_reasoning_tokens_gemini(_local_model_cost_map):
    model = "gemini-2.5-flash"
    custom_llm_provider = "gemini"

    usage = Usage(
        completion_tokens=1578,
        prompt_tokens=17,
        total_tokens=1595,
        completion_tokens_details=CompletionTokensDetailsWrapper(
            accepted_prediction_tokens=None,
            audio_tokens=None,
            reasoning_tokens=952,
            rejected_prediction_tokens=None,
            text_tokens=626,
        ),
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=None, cached_tokens=None, text_tokens=17, image_tokens=None
        ),
    )
    model_cost_map = _MC[model]
    prompt_cost, completion_cost = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider=custom_llm_provider,
    )

    assert round(prompt_cost, 10) == round(
        model_cost_map["input_cost_per_token"] * usage.prompt_tokens,
        10,
    )
    assert round(completion_cost, 10) == round(
        (model_cost_map["output_cost_per_token"] * usage.completion_tokens_details.text_tokens)
        + (model_cost_map["output_cost_per_reasoning_token"] * usage.completion_tokens_details.reasoning_tokens),
        10,
    )


def test_image_tokens_with_custom_pricing():
    """Test that image_tokens in completion are properly costed with output_cost_per_image_token."""
    from unittest.mock import patch

    # Mock model info with image token pricing
    mock_model_info = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "output_cost_per_image_token": 5e-6,  # Custom pricing for image tokens in output
    }

    usage = Usage(
        completion_tokens=1720,  # text_tokens (600) + image_tokens (1120)
        prompt_tokens=14,
        total_tokens=1734,
        completion_tokens_details=CompletionTokensDetailsWrapper(
            accepted_prediction_tokens=None,
            audio_tokens=None,
            reasoning_tokens=0,
            rejected_prediction_tokens=None,
            text_tokens=600,
            image_tokens=1120,
        ),
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=None, cached_tokens=None, text_tokens=14, image_tokens=None
        ),
    )

    with _model_info(mock_model_info):
        prompt_cost, completion_cost = generic_cost_per_token(
            model="test-model", usage=usage, custom_llm_provider="gemini"
        )

    # Expected costs:
    # Prompt: 14 * 1e-6
    # Completion: (600 * 2e-6) + (1120 * 5e-6)
    expected_prompt_cost = 14 * 1e-6
    expected_completion_cost = (600 * 2e-6) + (1120 * 5e-6)

    assert round(prompt_cost, 12) == round(expected_prompt_cost, 12)
    assert round(completion_cost, 12) == round(expected_completion_cost, 12)


def test_image_tokens_fallback_to_base_cost():
    """Test that image_tokens fall back to base cost when output_cost_per_image_token is not set."""
    from unittest.mock import patch

    # Mock model info without image token pricing
    mock_model_info = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        # No output_cost_per_image_token defined
    }

    usage = Usage(
        completion_tokens=1720,
        prompt_tokens=14,
        total_tokens=1734,
        completion_tokens_details=CompletionTokensDetailsWrapper(
            accepted_prediction_tokens=None,
            audio_tokens=None,
            reasoning_tokens=0,
            rejected_prediction_tokens=None,
            text_tokens=600,
            image_tokens=1120,
        ),
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=None, cached_tokens=None, text_tokens=14, image_tokens=None
        ),
    )

    with _model_info(mock_model_info):
        prompt_cost, completion_cost = generic_cost_per_token(
            model="test-model", usage=usage, custom_llm_provider="gemini"
        )

    # Expected costs:
    # Prompt: 14 * 1e-6
    # Completion: (600 * 2e-6) + (1120 * 2e-6)  # image_tokens use base cost
    expected_prompt_cost = 14 * 1e-6
    expected_completion_cost = (600 * 2e-6) + (1120 * 2e-6)

    assert round(prompt_cost, 12) == round(expected_prompt_cost, 12)
    assert round(completion_cost, 12) == round(expected_completion_cost, 12)


def test_video_input_tokens_gemini_omni_flash_preview(_local_model_cost_map):
    """Video input tokens are billed at the standard input rate instead of being dropped."""
    model = "gemini-omni-flash-preview"

    usage = Usage(
        completion_tokens=10,
        prompt_tokens=10050,
        total_tokens=10060,
        completion_tokens_details=CompletionTokensDetailsWrapper(text_tokens=10),
        prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=50, video_tokens=10000),
    )
    model_cost_map = _MC[f"gemini/{model}"]

    prompt_cost, _ = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider="gemini",
    )

    assert round(prompt_cost, 10) == round(
        model_cost_map["input_cost_per_token"] * usage.prompt_tokens,
        10,
    )


def test_video_tokens_fallback_to_base_cost():
    """Video output tokens fall back to the base output rate when output_cost_per_video_token is not set."""
    from unittest.mock import patch

    mock_model_info = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
    }

    usage = Usage(
        completion_tokens=1720,
        prompt_tokens=14,
        total_tokens=1734,
        completion_tokens_details=CompletionTokensDetailsWrapper(
            text_tokens=600,
            video_tokens=1120,
        ),
        prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=14),
    )

    with _model_info(mock_model_info):
        prompt_cost, completion_cost = generic_cost_per_token(
            model="test-model", usage=usage, custom_llm_provider="gemini"
        )

    assert round(prompt_cost, 12) == round(14 * 1e-6, 12)
    assert round(completion_cost, 12) == round((600 + 1120) * 2e-6, 12)


def test_get_token_base_cost_picks_highest_crossed_tier():
    """Regression test for #30345.

    With graduated tiers at 90k and 128k whose keys have different digit lengths, a request
    crossing both must be billed at the highest tier it crosses (128k), not the lower one that
    happens to sort first lexicographically.
    """
    model_info = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "input_cost_per_token_above_90k_tokens": 5e-6,
        "input_cost_per_token_above_128k_tokens": 9e-6,
    }
    usage = Usage(prompt_tokens=150_000, completion_tokens=10, total_tokens=150_010)

    prompt_base_cost = _billed_rates(model_info, usage).input_cost_per_token

    assert prompt_base_cost == 9e-6


def _register_off_peak_reasoning_model(
    model_name: str, off_peak_pricing: dict, reasoning_rate: float | None = 4e-6, **service_tier_rates: float
) -> None:
    reasoning_entry = {} if reasoning_rate is None else {"output_cost_per_reasoning_token": reasoning_rate}
    _NO_LITELLM.register_model(
        {
            model_name: {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 1e-6,
                "output_cost_per_token": 2e-6,
                "cache_read_input_token_cost": 1e-7,
                "cache_creation_input_token_cost": 1.25e-6,
                "off_peak_pricing": off_peak_pricing,
                **reasoning_entry,
                **service_tier_rates,
            }
        }
    )


def _off_peak_reasoning_usage() -> Usage:
    return Usage(
        prompt_tokens=100,
        completion_tokens=80,
        total_tokens=180,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=30, text_tokens=50),
    )


def test_calculate_cache_writing_cost():
    """Test the calculate_cache_writing_cost function with detailed cache creation token breakdown."""

    # Test case 1: With cache creation token details (matching the provided input)
    cache_creation_tokens = 14055
    cache_creation_token_details = CacheCreationTokenDetails(
        ephemeral_5m_input_tokens=56, ephemeral_1h_input_tokens=13999
    )
    cache_creation_cost_above_1hr = 6e-06
    cache_creation_cost = 3.75e-06

    result = calculate_cache_writing_cost(
        cache_creation_tokens=cache_creation_tokens,
        cache_creation_token_details=cache_creation_token_details,
        cache_creation_cost=cache_creation_cost,
        cache_creation_cost_by_ttl={"1hr": cache_creation_cost_above_1hr, "12hr": cache_creation_cost_above_1hr},
    )

    # Expected calculation:
    # 5m tokens: 56 * 3.75e-06 = 0.00021
    # 1h tokens: 13999 * 6e-06 = 0.083994
    # Total: 0.00021 + 0.083994 = 0.084204
    expected_cost = (56 * 3.75e-06) + (13999 * 6e-06)

    assert round(result, 6) == round(expected_cost, 6)
    assert round(result, 6) == 0.084204

    # Test case 2: Without cache creation token details (fallback behavior)
    cache_creation_tokens_no_details = 1000
    cache_creation_token_details_none = None
    cache_creation_cost_fallback = 5e-06

    result_no_details = calculate_cache_writing_cost(
        cache_creation_tokens=cache_creation_tokens_no_details,
        cache_creation_token_details=cache_creation_token_details_none,
        cache_creation_cost=cache_creation_cost_fallback,
        cache_creation_cost_by_ttl={"1hr": cache_creation_cost_above_1hr, "12hr": cache_creation_cost_above_1hr},
    )

    # Expected calculation when no details: 1000 * 5e-06 = 0.005
    expected_cost_no_details = 1000 * 5e-06

    assert round(result_no_details, 6) == round(expected_cost_no_details, 6)
    assert result_no_details == 0.005

    # Test case 3: With cache creation token details but None values
    cache_creation_token_details_partial = CacheCreationTokenDetails(
        ephemeral_5m_input_tokens=None, ephemeral_1h_input_tokens=100
    )

    result_partial = calculate_cache_writing_cost(
        cache_creation_tokens=500,
        cache_creation_token_details=cache_creation_token_details_partial,
        cache_creation_cost=3e-06,
        cache_creation_cost_by_ttl={"1hr": 6e-06, "12hr": 6e-06},
    )

    expected_cost_partial = (400 * 3e-06) + (100 * 6e-06)

    assert round(result_partial, 6) == round(expected_cost_partial, 6)

    # Test case 4: Zero costs
    result_zero = calculate_cache_writing_cost(
        cache_creation_tokens=1000,
        cache_creation_token_details=CacheCreationTokenDetails(
            ephemeral_5m_input_tokens=50, ephemeral_1h_input_tokens=950
        ),
        cache_creation_cost=0.0,
        cache_creation_cost_by_ttl={"1hr": 0.0, "12hr": 0.0},
    )

    assert result_zero == 0.0


@pytest.mark.parametrize("field", CacheCreationTokenDetails.model_fields)
def test_calculate_cache_writing_cost_bills_every_reported_lifetime(field: str) -> None:
    cost = calculate_cache_writing_cost(
        cache_creation_tokens=10,
        cache_creation_token_details=CacheCreationTokenDetails(**{field: 10}),
        cache_creation_cost=2.0,
        cache_creation_cost_by_ttl={"1hr": 2.0, "12hr": 2.0},
    )
    assert cost == 20.0


def test_calculate_cache_writing_cost_bills_writes_of_an_unknown_lifetime_at_the_base_rate() -> None:
    cost = calculate_cache_writing_cost(
        cache_creation_tokens=10,
        cache_creation_token_details=CacheCreationTokenDetails(
            ephemeral_30m_input_tokens=2, ephemeral_12h_input_tokens=3
        ),
        cache_creation_cost=1.0,
        cache_creation_cost_by_ttl={"1hr": 4.0, "12hr": 4.0},
    )
    assert cost == 2 * 1.0 + 3 * 4.0 + 5 * 1.0


@pytest.mark.parametrize(
    ("prompt_tokens", "service_tier", "write_rate", "twelve_hour_rate"),
    [
        (10_000, "default", 2e-6, 4e-6),
        (10_000, "flex", 1e-6, 2e-6),
        (10_000, "priority", 3e-6, 6e-6),
        (300_000, "default", 4e-6, 8e-6),
        (300_000, "flex", 2e-6, 4e-6),
        (300_000, "priority", 6e-6, 12e-6),
    ],
)
def test_generic_cost_per_token_prices_12h_cache_writes_at_prompt_threshold(
    prompt_tokens: int, service_tier: str, write_rate: float, twelve_hour_rate: float
) -> None:
    model_info: Final[ModelInfo] = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "cache_creation_input_token_cost": 2e-6,
        "cache_creation_input_token_cost_flex": 1e-6,
        "cache_creation_input_token_cost_priority": 3e-6,
        "cache_creation_input_token_cost_above_272k_tokens": 4e-6,
        "cache_creation_input_token_cost_above_272k_tokens_flex": 2e-6,
        "cache_creation_input_token_cost_above_272k_tokens_priority": 6e-6,
        "cache_creation_input_token_cost_above_12hr": 4e-6,
        "cache_creation_input_token_cost_above_12hr_flex": 2e-6,
        "cache_creation_input_token_cost_above_12hr_priority": 6e-6,
        "cache_creation_input_token_cost_above_12hr_above_272k_tokens": 8e-6,
        "cache_creation_input_token_cost_above_12hr_above_272k_tokens_flex": 4e-6,
        "cache_creation_input_token_cost_above_12hr_above_272k_tokens_priority": 12e-6,
    }
    usage: Final = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=0,
        total_tokens=prompt_tokens,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cache_creation_tokens=5_000,
            cache_creation_token_details=CacheCreationTokenDetails(
                ephemeral_30m_input_tokens=3_000, ephemeral_12h_input_tokens=2_000
            ),
        ),
    )

    result: Final = generic_cost_per_token(
        model="test-12h-cache-write",
        usage=usage,
        custom_llm_provider="openai",
        service_tier=None if service_tier == "default" else service_tier,
        model_info=model_info,
    )

    assert result[0] == pytest.approx(
        (usage.prompt_tokens - usage.prompt_tokens_details.cache_creation_tokens) * model_info["input_cost_per_token"]
        + 3_000 * write_rate
        + 2_000 * twelve_hour_rate
    )


def test_generic_cost_per_token_falls_back_to_default_for_missing_12h_rate() -> None:
    model_info: Final[ModelInfo] = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "cache_creation_input_token_cost": 3e-6,
    }
    usage: Final = Usage(
        prompt_tokens=100,
        completion_tokens=0,
        total_tokens=100,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cache_creation_tokens=100,
            cache_creation_token_details=CacheCreationTokenDetails(ephemeral_12h_input_tokens=100),
        ),
    )

    result: Final = generic_cost_per_token(
        model="test-12h-cache-write-fallback",
        usage=usage,
        custom_llm_provider="openai",
        model_info=model_info,
    )

    assert result[0] == pytest.approx(100 * model_info["cache_creation_input_token_cost"])


def test_cache_writing_cost_with_zero_creation_tokens_and_ephemeral_details():
    """
    Regression test: when cache_creation_tokens is 0 but cache_creation_token_details
    has non-zero ephemeral tokens, the cost must still be calculated.
    """
    cache_creation_cost = 3.75e-06
    cache_creation_cost_above_1hr = 6e-06
    model_info: ModelInfo = {
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
        "cache_creation_input_token_cost": cache_creation_cost,
        "cache_creation_input_token_cost_above_1hr": cache_creation_cost_above_1hr,
    }
    details = PromptTokensDetailsWrapper(
        cache_creation_token_details=CacheCreationTokenDetails(
            ephemeral_5m_input_tokens=100,
            ephemeral_1h_input_tokens=200,
        ),
    )
    details.cache_creation_tokens = 0
    usage = Usage(prompt_tokens=300, completion_tokens=0, total_tokens=300, prompt_tokens_details=details)

    prompt_cost, _ = generic_cost_per_token(
        model="cache-write-fixture", usage=usage, custom_llm_provider="anthropic", model_info=model_info
    )

    assert usage.prompt_tokens_details.cache_creation_tokens == 0
    assert prompt_cost == pytest.approx((100 * cache_creation_cost) + (200 * cache_creation_cost_above_1hr))


def test_service_tier_ultrafast_pricing():
    """An ultrafast request bills the *_ultrafast rates for all token types.

    Regression for the ultrafast service tier being absent from ServiceTier:
    the cost-key lookup silently returned the standard keys, undercounting
    every ultrafast request.
    """
    cached_tokens = 200
    cache_write_tokens = 300
    text_tokens = 500
    usage = Usage(
        prompt_tokens=text_tokens + cached_tokens + cache_write_tokens,
        completion_tokens=400,
        total_tokens=text_tokens + cached_tokens + cache_write_tokens + 400,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=cached_tokens, cache_write_tokens=cache_write_tokens
        ),
    )
    model_info: ModelInfo = {
        "key": "gpt-5.6-sol",
        "input_cost_per_token": 5e-06,
        "output_cost_per_token": 3e-05,
        "cache_creation_input_token_cost": 6.25e-06,
        "cache_read_input_token_cost": 5e-07,
        "input_cost_per_token_ultrafast": 5e-05,
        "output_cost_per_token_ultrafast": 3e-04,
        "cache_creation_input_token_cost_ultrafast": 6.25e-05,
        "cache_read_input_token_cost_ultrafast": 5e-06,
    }

    prompt_cost, completion_cost = generic_cost_per_token(
        model="gpt-5.6-sol",
        usage=usage,
        custom_llm_provider="openai",
        service_tier="ultrafast",
        model_info=model_info,
    )

    expected_prompt_cost = text_tokens * 5e-05 + cached_tokens * 5e-06 + cache_write_tokens * 6.25e-05
    assert prompt_cost == pytest.approx(expected_prompt_cost)
    assert completion_cost == pytest.approx(400 * 3e-04)


def test_query_count_is_free_without_a_per_query_price(_local_model_cost_map):
    usage = Usage(
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
        prompt_tokens_details=PromptTokensDetailsWrapper(query_count=1),
    )

    prompt_cost, _ = generic_cost_per_token(model="text-embedding-3-small", usage=usage, custom_llm_provider="openai")

    assert prompt_cost == 0.0


class _IndexOnly:
    def __index__(self) -> int:
        return 2


def test_get_cost_per_unit_falls_back_from_service_tier_key_to_base():
    usage = Usage(prompt_tokens=10, completion_tokens=0, total_tokens=10)
    model_info = {"input_cost_per_token": 2e-6, "output_cost_per_token": 0.0}
    # service-tier key is absent -> falls back to the base key
    assert _billed_rates(model_info, usage, service_tier="priority").input_cost_per_token == 2e-6
    # service-tier key present -> used directly, no fallback
    model_info_direct = {
        "input_cost_per_token_priority": 5e-6,
        "input_cost_per_token": 2e-6,
        "output_cost_per_token": 0.0,
    }
    assert _billed_rates(model_info_direct, usage, service_tier="priority").input_cost_per_token == 5e-6


@pytest.mark.parametrize(
    "field", ("output_cost_per_token", "cache_read_input_token_cost", "cache_creation_input_token_cost")
)
def test_flat_input_price_keeps_other_token_thresholds(field: str) -> None:
    from typing import Final, cast

    info: Final = cast(
        ModelInfo,
        {
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
            "cache_read_input_token_cost": 0.003,
            "cache_creation_input_token_cost": 0.004,
            f"{field}_above_300k_tokens": 0.005,
        },
    )
    rates: Final = _billed_rates(
        model_info=info,
        usage=Usage(prompt_tokens=300_001, completion_tokens=3, total_tokens=300_004),
    )
    assert rates.input_cost_per_token == 0.001
    assert rates.output_cost_per_token == (0.005 if field == "output_cost_per_token" else 0.002)
    assert rates.cache_creation_input_token_cost == (0.005 if field == "cache_creation_input_token_cost" else 0.004)
    assert rates.cache_read_input_token_cost == (0.005 if field == "cache_read_input_token_cost" else 0.003)


@pytest.mark.parametrize("prompt_tokens", (200_000, 200_001, 512_000, 512_001))
@pytest.mark.parametrize("higher_rate", (0.0, 0.009))
def test_mixed_token_thresholds_preserve_each_crossed_rate(prompt_tokens: int, higher_rate: float) -> None:
    from typing import Final, cast

    info: Final = cast(
        ModelInfo,
        {
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
            "cache_read_input_token_cost": 0.003,
            "cache_creation_input_token_cost": 0.004,
            "input_cost_per_token_above_200k_tokens": 0.005,
            "output_cost_per_token_above_200k_tokens": 0.006,
            "cache_creation_input_token_cost_above_200k_tokens": 0.007,
            "cache_read_input_token_cost_above_512k_tokens": higher_rate,
            "output_cost_per_token_above_512k_tokens": higher_rate,
        },
    )
    rates: Final = _billed_rates(
        model_info=info,
        usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=3, total_tokens=prompt_tokens + 3),
    )
    assert rates.input_cost_per_token == (0.005 if prompt_tokens > 200_000 else 0.001)
    assert rates.output_cost_per_token == (
        higher_rate if prompt_tokens > 512_000 else 0.006 if prompt_tokens > 200_000 else 0.002
    )
    assert rates.cache_creation_input_token_cost == (0.007 if prompt_tokens > 200_000 else 0.004)
    assert rates.cache_read_input_token_cost == (higher_rate if prompt_tokens > 512_000 else 0.003)


def test_threshold_keys_exclude_service_tier_variants():
    from typing import cast

    # The service-tier-suffixed above-threshold key must be excluded from
    # threshold detection. The _priority variant has a higher threshold (300k),
    # so if it were not excluded it would sort first and drive a 9e-6 rate for
    # this non-tier request. With the exclusion only the standard 200k key
    # applies, giving 3e-6.
    model_info = cast(
        ModelInfo,
        {
            "input_cost_per_token": 1e-6,
            "input_cost_per_token_above_200k_tokens": 3e-6,
            "input_cost_per_token_above_300k_tokens_priority": 9e-6,
            "output_cost_per_token": 2e-6,
        },
    )
    usage = Usage(prompt_tokens=350_000, completion_tokens=1_000, total_tokens=351_000)
    assert _billed_rates(model_info=model_info, usage=usage).input_cost_per_token == 3e-6


def test_generic_cost_per_token_backs_out_cache_write_tokens_from_text_tokens(_local_model_cost_map):
    """
    Regression for #34801: when a provider reports text_tokens covering the whole
    prompt alongside cache-write tokens (and no cache reads), the cache-write tokens
    must be backed out of the text total instead of being billed twice.
    """

    model = "gpt-5.6"
    usage = Usage(
        prompt_tokens=1000,
        completion_tokens=10,
        total_tokens=1010,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=0, cache_write_tokens=800, text_tokens=1000),
    )

    prompt_cost, _ = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openai")

    info = _get_model_info(model=model, custom_llm_provider="openai")
    expected_prompt = 200 * info["input_cost_per_token"] + 800 * info["cache_creation_input_token_cost"]
    assert prompt_cost == pytest.approx(expected_prompt)


def _custom_priced_usage() -> Usage:
    return Usage(
        prompt_tokens=1000,
        completion_tokens=500,
        total_tokens=1500,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=800, cache_creation_tokens=100),
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=200),
    )


def test_billed_token_rates_follow_the_token_tier_the_breakdown_bills_at(monkeypatch):
    monkeypatch.setitem(
        _MC,
        "tiered-cache-model",
        {
            "input_cost_per_token": 3e-6,
            "output_cost_per_token": 15e-6,
            "cache_read_input_token_cost": 3e-7,
            "cache_creation_input_token_cost": 3.75e-6,
            "input_cost_per_token_above_200k_tokens": 6e-6,
            "output_cost_per_token_above_200k_tokens": 3e-5,
            "cache_read_input_token_cost_above_200k_tokens": 6e-7,
            "cache_creation_input_token_cost_above_200k_tokens": 7.5e-6,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )
    usage = Usage(
        prompt_tokens=250_000,
        completion_tokens=1_000,
        total_tokens=251_000,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=200_000, cache_creation_tokens=10_000),
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=200),
    )

    rates = get_billed_token_rates(model="tiered-cache-model", custom_llm_provider="openai", usage=usage)

    assert rates == BilledTokenRates(
        input_cost_per_token=6e-6,
        output_cost_per_token=3e-5,
        cache_read_input_token_cost=6e-7,
        cache_read_input_audio_token_cost=6e-7,
        cache_creation_input_token_cost=7.5e-6,
        cache_creation_input_token_cost_by_ttl={"1hr": 7.5e-6, "12hr": 7.5e-6},
        output_cost_per_reasoning_token=3e-5,
    )
    # breakdown assertions dropped (D7); the totals bill at the same rates:
    prompt_cost, completion_cost = generic_cost_per_token(model="tiered-cache-model", usage=usage, custom_llm_provider="openai")
    assert prompt_cost == pytest.approx(40_000 * 6e-6 + 200_000 * 6e-7 + 10_000 * 7.5e-6)
    assert completion_cost == pytest.approx(1_000 * 3e-5)


def test_billed_token_rates_are_none_for_an_unpriced_model():
    usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)

    assert get_billed_token_rates(model="no-such-model-anywhere", custom_llm_provider="openai", usage=usage) is None


@pytest.mark.parametrize("has_image", [False, True])
@pytest.mark.parametrize("thoughts", [0, 40])
@pytest.mark.parametrize("gemini_usage", [False, True])
@pytest.mark.parametrize("explicit_breakdown", [False, True])
def test_image_response_unitemized_output_uses_returned_images(
    has_image: bool, thoughts: int, gemini_usage: bool, explicit_breakdown: bool
) -> None:
    prices: Final[ModelInfo] = {
        "input_cost_per_token": 2e-6,
        "output_cost_per_token": 3e-6,
        "output_cost_per_image_token": 7e-5,
    }
    response: Final = ImageResponse(
        data=[ImageObject(b64_json="x")] if has_image else [],
        usage=transform_gemini_image_usage(
            {
                "promptTokenCount": 5,
                "candidatesTokenCount": 25,
                "thoughtsTokenCount": thoughts,
                "totalTokenCount": 30 + thoughts,
                **({"candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 25}]} if explicit_breakdown else {}),
            }
        )
        if gemini_usage
        else ImageUsage(
            input_tokens=5,
            input_tokens_details=ImageUsageInputTokensDetails(text_tokens=5, image_tokens=0),
            output_tokens=25 + thoughts,
            total_tokens=30 + thoughts,
            **(
                {"output_tokens_details": {"text_tokens": 25, "image_tokens": 0, "reasoning_tokens": thoughts}}
                if explicit_breakdown
                else {"output_tokens_details": {"reasoning_tokens": thoughts}}
            ),
        ),
    )
    expected_output_rate: Final = 7e-5 if has_image and not explicit_breakdown else 3e-6
    assert calculate_image_response_cost_from_usage(
        model="gemini-image-test", image_response=response, custom_llm_provider="gemini", model_info=prices
    ) == pytest.approx(5 * 2e-6 + 25 * expected_output_rate + thoughts * 3e-6)


GEMINI_DAY0_LAUNCH_PRICING = [
    ("gemini-3.6-flash", 7.5e-07, 3.75e-06, 7.5e-08),
    ("gemini/gemini-3.6-flash", 7.5e-07, 3.75e-06, 7.5e-08),
    ("vertex_ai/gemini-3.6-flash", 7.5e-07, 3.75e-06, 7.5e-08),
    ("gemini-3.5-flash-lite", 3e-07, 2.5e-06, 3e-08),
    ("gemini/gemini-3.5-flash-lite", 3e-07, 2.5e-06, 3e-08),
    ("vertex_ai/gemini-3.5-flash-lite", 3e-07, 2.5e-06, 3e-08),
]


GEMINI_36_FLASH_SERVICE_TIER_PRICING = [
    (None, 7.5e-07, 3.75e-06, 7.5e-08),
    ("flex", 3.75e-07, 1.875e-06, 3.75e-08),
    ("priority", 1.35e-06, 6.75e-06, 1.35e-07),
]


GEMINI_35_FLASH_LITE_TIER_RATES_BY_SURFACE = [
    ("gemini", None, 3e-07, 2.5e-06, 3e-08),
    ("gemini", "flex", 1.5e-07, 1.25e-06, 2e-08),
    ("gemini", "priority", 5.4e-07, 4.5e-06, 5e-08),
    ("vertex_ai", None, 3e-07, 2.5e-06, 3e-08),
    ("vertex_ai", "flex", 1.5e-07, 1.25e-06, 1.5e-08),
    ("vertex_ai", "priority", 5.4e-07, 4.5e-06, 5.4e-08),
]


def test_fast_service_tier_is_case_insensitive(_local_model_cost_map):

    usage = Usage(prompt_tokens=1_000, completion_tokens=500)

    assert generic_cost_per_token(
        model="gpt-5.6-sol", usage=usage, custom_llm_provider="openai", service_tier="FAST"
    ) == generic_cost_per_token(model="gpt-5.6-sol", usage=usage, custom_llm_provider="openai", service_tier="fast")


def test_priority_reasoning_tokens_bill_at_the_priority_output_rate(_local_model_cost_map):
    """Regression: gemini-3.5-flash publishes priority output pricing but no priority
    reasoning key, so reasoning tokens under priority/fast were billed at the standard
    output_cost_per_reasoning_token instead of following the tier's output rate."""

    usage = Usage(
        prompt_tokens=1_000,
        completion_tokens=5_000,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=4_000),
    )

    model_info = _get_model_info(model="gemini-3.5-flash", custom_llm_provider="gemini")
    standard_output_rate = model_info["output_cost_per_token"]
    standard_reasoning_rate = model_info["output_cost_per_reasoning_token"]
    priority_output_rate = model_info["output_cost_per_token_priority"]
    assert priority_output_rate is not None
    assert priority_output_rate != standard_reasoning_rate

    standard = generic_cost_per_token(
        model="gemini-3.5-flash", usage=usage, custom_llm_provider="gemini", service_tier=None
    )
    priority = generic_cost_per_token(
        model="gemini-3.5-flash", usage=usage, custom_llm_provider="gemini", service_tier="priority"
    )
    fast = generic_cost_per_token(
        model="gemini-3.5-flash", usage=usage, custom_llm_provider="gemini", service_tier="fast"
    )

    assert standard[1] == pytest.approx(1_000 * standard_output_rate + 4_000 * standard_reasoning_rate, rel=1e-9)
    assert priority[1] == pytest.approx(5_000 * priority_output_rate, rel=1e-9)
    assert fast == priority


def test_explicit_tier_reasoning_key_wins_over_the_tier_output_rate():

    model_info = {
        "input_cost_per_token": 1e-06,
        "output_cost_per_token": 4e-06,
        "output_cost_per_reasoning_token": 6e-06,
        "input_cost_per_token_priority": 2e-06,
        "output_cost_per_token_priority": 8e-06,
        "output_cost_per_reasoning_token_priority": 1.2e-05,
    }
    usage = Usage(
        prompt_tokens=100,
        completion_tokens=1_000,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=600),
    )

    _, completion_cost = generic_cost_per_token(
        model="synthetic-model",
        usage=usage,
        custom_llm_provider="openai",
        service_tier="priority",
        model_info=model_info,
    )

    assert completion_cost == pytest.approx(400 * 8e-06 + 600 * 1.2e-05, rel=1e-9)


def test_null_tier_reasoning_key_falls_back_to_the_tier_output_rate():
    """get_model_info dumps every ModelInfo field, so an unpublished tier reasoning key
    arrives as an explicit None and must not shadow the tier output rate."""

    model_info = {
        "input_cost_per_token": 1e-06,
        "output_cost_per_token": 4e-06,
        "output_cost_per_reasoning_token": 6e-06,
        "output_cost_per_reasoning_token_priority": None,
        "input_cost_per_token_priority": 2e-06,
        "output_cost_per_token_priority": 8e-06,
    }
    usage = Usage(
        prompt_tokens=100,
        completion_tokens=1_000,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=600),
    )

    _, completion_cost = generic_cost_per_token(
        model="synthetic-model",
        usage=usage,
        custom_llm_provider="openai",
        service_tier="priority",
        model_info=model_info,
    )

    assert completion_cost == pytest.approx(1_000 * 8e-06, rel=1e-9)


GEMINI_37_FLASH_LAUNCH_PRICING = [
    ("gemini-3.7-flash", 7.5e-07, 3.75e-06, 7.5e-08),
    ("gemini/gemini-3.7-flash", 7.5e-07, 3.75e-06, 7.5e-08),
    ("vertex_ai/gemini-3.7-flash", 7.5e-07, 3.75e-06, 7.5e-08),
]


GEMINI_38_FLASH_LAUNCH_PRICING = [
    ("gemini-3.8-flash", 7.5e-07, 3.75e-06, 7.5e-08),
    ("gemini/gemini-3.8-flash", 7.5e-07, 3.75e-06, 7.5e-08),
    ("vertex_ai/gemini-3.8-flash", 7.5e-07, 3.75e-06, 7.5e-08),
]


GEMINI_38_FLASH_FIELDS_SHARED_WITH_37_FLASH = (
    "input_cost_per_token",
    "output_cost_per_token",
    "output_cost_per_reasoning_token",
    "cache_read_input_token_cost",
    "input_cost_per_token_batches",
    "output_cost_per_token_batches",
    "input_cost_per_token_flex",
    "output_cost_per_token_flex",
    "cache_read_input_token_cost_flex",
    "input_cost_per_token_priority",
    "output_cost_per_token_priority",
    "cache_read_input_token_cost_priority",
    "search_context_cost_per_query",
    "google_maps_grounding_cost_per_query",
    "prompt_cache_min_tokens",
    "max_input_tokens",
    "max_output_tokens",
    "supports_reasoning",
    "supports_function_calling",
    "supports_prompt_caching",
    "supports_vision",
    "supports_pdf_input",
    "supports_audio_input",
    "supports_video_input",
    "supports_response_schema",
    "supports_tool_choice",
    "supports_web_search",
    "supports_url_context",
)


def test_generic_cost_per_token_keeps_billing_reasoning_reported_beside_text_tokens(
    _local_model_cost_map: None,
) -> None:
    """Providers whose text_tokens exclude reasoning (text + reasoning == completion) stay billed in full."""

    model = "gpt-realtime-2.1-mini"
    usage = Usage(
        prompt_tokens=100,
        completion_tokens=44,
        total_tokens=144,
        completion_tokens_details=CompletionTokensDetailsWrapper(text_tokens=25, audio_tokens=0, reasoning_tokens=19),
    )

    _, completion_cost = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openai")

    info = _get_model_info(model=model, custom_llm_provider="openai")
    assert completion_cost == pytest.approx(44 * info["output_cost_per_token"])


def test_generic_cost_per_token_strips_only_the_reasoning_share_when_text_over_reports(
    _local_model_cost_map: None,
) -> None:
    """Text over-reported past the reasoning share keeps its extra tokens billed; only the nested reasoning is netted out."""

    model = "gpt-realtime-2.1-mini"
    usage = Usage(
        prompt_tokens=120,
        completion_tokens=100,
        total_tokens=220,
        completion_tokens_details=CompletionTokensDetailsWrapper(text_tokens=100, audio_tokens=70, reasoning_tokens=10),
    )

    _, completion_cost = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openai")

    info = _get_model_info(model=model, custom_llm_provider="openai")
    # breakdown assertion dropped (D7)
    assert completion_cost == pytest.approx(
        100 * info["output_cost_per_token"] + 70 * info["output_cost_per_audio_token"]
    )


def test_generic_cost_per_token_bills_nested_reasoning_once_beside_audio_output(_local_model_cost_map: None) -> None:
    """Audio-output realtime usage nests reasoning inside text_tokens next to audio_tokens; text is billed net of it."""

    model = "gpt-realtime-2.1-mini"
    usage = Usage(
        prompt_tokens=120,
        completion_tokens=100,
        total_tokens=220,
        completion_tokens_details=CompletionTokensDetailsWrapper(text_tokens=30, audio_tokens=70, reasoning_tokens=20),
    )

    _, completion_cost = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openai")

    info = _get_model_info(model=model, custom_llm_provider="openai")
    # breakdown assertion dropped (D7)
    assert completion_cost == pytest.approx(
        30 * info["output_cost_per_token"] + 70 * info["output_cost_per_audio_token"]
    )


def test_cached_audio_tokens_fall_back_to_cache_read_input_token_cost() -> None:
    model_info: ModelInfo = {
        "input_cost_per_token": 4e-6,
        "input_cost_per_audio_token": 32e-6,
        "cache_read_input_token_cost": 5e-7,
    }
    usage = Usage(
        prompt_tokens=283,
        completion_tokens=0,
        total_tokens=283,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            text_tokens=116,
            audio_tokens=167,
            cached_tokens=192,
            cached_tokens_details={"text_tokens": 64, "audio_tokens": 128},
        ),
    )

    prompt_cost, _ = generic_cost_per_token(
        model="some-realtime-model",
        usage=usage,
        custom_llm_provider="openai",
        model_info=model_info,
    )
    expected = 52 * 4e-6 + 64 * 5e-7 + 39 * 32e-6 + 128 * 5e-7
    assert prompt_cost == pytest.approx(expected)


@pytest.mark.parametrize(
    ("cache_rates", "current_time", "expected_creation", "expected_creation_1h"),
    (
        pytest.param({}, None, 2e-7, 2e-7, id="no-write-price-uses-the-input-rate"),
        pytest.param(
            {"cache_creation_input_token_cost": 2.5e-7}, None, 2.5e-7, 2.5e-7, id="no-1h-price-uses-the-write-price"
        ),
        pytest.param({"cache_creation_input_token_cost": 0.0}, None, 0.0, 0.0, id="explicit-zero-stays-zero"),
        # off-peak and tiered_pricing rows dropped: no row of the four providers uses them (D1)
    ),
)
def test_get_token_base_cost_resolves_missing_cache_write_rates_like_the_tiered_path(
    cache_rates: Mapping[str, float | Mapping[str, float | str]],
    current_time: datetime | None,
    expected_creation: float,
    expected_creation_1h: float,
) -> None:
    model_info = {"input_cost_per_token": 2e-7, "output_cost_per_token": 1.25e-6, **cache_rates}
    usage = Usage(prompt_tokens=10, completion_tokens=1, total_tokens=11)

    rates = _billed_rates(model_info, usage, current_time=current_time)

    assert rates.cache_creation_input_token_cost == pytest.approx(expected_creation)
    assert calculate_cache_writing_cost(
        cache_creation_tokens=3,
        cache_creation_token_details=CacheCreationTokenDetails(
            ephemeral_1h_input_tokens=1, ephemeral_12h_input_tokens=2
        ),
        cache_creation_cost=rates.cache_creation_input_token_cost,
        cache_creation_cost_by_ttl=rates.cache_creation_input_token_cost_by_ttl,
    ) == pytest.approx(3 * expected_creation_1h)


def _image_response(num_images: int = 1, usage: ImageUsage | None = None) -> ImageResponse:
    return ImageResponse(
        data=[ImageObject(url="https://example.com/img.png") for _ in range(num_images)],
        usage=usage,
    )


def _batch_rates_model_info(**rates: object) -> ModelInfo:
    return cast(ModelInfo, dict(rates))


# The two upstream tests below register a row with ``litellm.register_model``;
# literllm takes no custom rows (D6), so the row is passed as ``model_info``.


def test_generic_cost_per_token_honors_non_standard_above_threshold():
    """A custom tier boundary (above 500k) applies past its limit."""
    model_info = {
        "litellm_provider": "openai",
        "mode": "chat",
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "input_cost_per_token_above_500k_tokens": 9e-6,
        "output_cost_per_token_above_500k_tokens": 18e-6,
    }
    prompt_tokens = 600000
    completion_tokens = 1000
    usage = Usage(
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, total_tokens=prompt_tokens + completion_tokens
    )
    prompt_cost, completion_cost = generic_cost_per_token(
        model="literllm-test-non-standard-tier", usage=usage, custom_llm_provider="openai", model_info=model_info
    )
    assert round(prompt_cost, 10) == round(9e-6 * prompt_tokens, 10)
    assert round(completion_cost, 10) == round(18e-6 * completion_tokens, 10)


def test_generic_cost_per_token_overlapping_cached_and_image_tokens():
    """cached_tokens and image_tokens reported as overlapping subsets of the prompt bill the overlap once."""
    model_info = {
        "litellm_provider": "openai",
        "mode": "chat",
        "input_cost_per_token": 1e-6,
        "cache_read_input_token_cost": 1e-7,
        "output_cost_per_token": 2e-6,
    }
    usage = Usage(
        prompt_tokens=100,
        completion_tokens=10,
        total_tokens=110,
        prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=None, cached_tokens=90, image_tokens=80),
    )
    prompt_cost, completion_cost = generic_cost_per_token(
        model="literllm-test-overlapping-cached-image", usage=usage, custom_llm_provider="openai", model_info=model_info
    )
    assert prompt_cost == pytest.approx(90 * 1e-7 + 10 * 1e-6)
    assert completion_cost == pytest.approx(10 * 2e-6)


# ---- Corrections after the triage audit: tests first recorded not applicable.


def test_generic_cost_per_token_gpt54_above_272k_tokens(_local_model_cost_map):
    """GPT-5.4/5.4-pro: prompts >272K input tokens priced at 2x input, 1.5x output."""
    model = "gpt-5.4"
    custom_llm_provider = "openai"

    model_cost_map = _MC[model]
    prompt_tokens = 273000
    completion_tokens = 1000
    usage = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    prompt_cost, completion_cost = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider=custom_llm_provider,
    )
    expected_prompt = model_cost_map["input_cost_per_token_above_272k_tokens"] * prompt_tokens
    expected_completion = model_cost_map["output_cost_per_token_above_272k_tokens"] * completion_tokens
    assert round(prompt_cost, 10) == round(expected_prompt, 10)
    assert round(completion_cost, 10) == round(expected_completion, 10)


def test_generic_cost_per_token_warm_prefix_cache_spanning_text_and_image_tokens():
    """A warm prefix cache covering text and image tokens bills the image tokens once.

    Upstream registers the row with ``litellm.register_model``; literllm takes no custom rows (D6),
    so the row is passed as ``model_info``.
    """
    model = "litellm-test-warm-prefix-cache-overlap"
    model_info = {
        "litellm_provider": "openai",
        "mode": "chat",
        "input_cost_per_token": 2e-6,
        "cache_read_input_token_cost": 5e-7,
        "output_cost_per_token": 6e-6,
    }
    usage = Usage(
        prompt_tokens=2461,
        completion_tokens=440,
        total_tokens=2901,
        prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=1319, cached_tokens=2432, image_tokens=1142),
    )

    prompt_cost, completion_cost = generic_cost_per_token(
        model=model, usage=usage, custom_llm_provider="openai", model_info=model_info
    )

    assert prompt_cost == pytest.approx(2432 * 5e-7 + 29 * 2e-6)
    assert completion_cost == pytest.approx(440 * 6e-6)


def test_service_tier_ultrafast_fallback_pricing(_local_model_cost_map):
    """Without *_ultrafast keys an ultrafast request bills the standard rate, not zero."""
    usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    std_prompt_cost, std_completion_cost = generic_cost_per_token(
        model="gpt-5.6-sol",
        usage=usage,
        custom_llm_provider="openai",
        service_tier=None,
    )
    ultrafast_prompt_cost, ultrafast_completion_cost = generic_cost_per_token(
        model="gpt-5.6-sol",
        usage=usage,
        custom_llm_provider="openai",
        service_tier="ultrafast",
    )

    assert std_prompt_cost + std_completion_cost > 0
    assert ultrafast_prompt_cost == pytest.approx(std_prompt_cost)
    assert ultrafast_completion_cost == pytest.approx(std_completion_cost)


def test_generic_cost_per_token_openai_cache_write_tokens_gpt_5_6(_local_model_cost_map):
    """OpenAI gpt-5.6 cache-write tokens (``cache_write_tokens``) bill at the cache-write rate."""
    model = "gpt-5.6"
    usage = Usage(
        prompt_tokens=1000,
        completion_tokens=10,
        total_tokens=1010,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=0, cache_write_tokens=800),
    )

    assert usage.prompt_tokens_details.cache_write_tokens == 800
    assert usage.prompt_tokens_details.cache_creation_tokens == 800

    prompt_cost, _ = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openai")

    info = _get_model_info(model=model, custom_llm_provider="openai")
    expected_prompt = (1000 - 800) * info["input_cost_per_token"] + 800 * info["cache_creation_input_token_cost"]
    assert prompt_cost == pytest.approx(expected_prompt)
    assert info["cache_creation_input_token_cost"] > info["input_cost_per_token"]
    assert prompt_cost > 1000 * info["input_cost_per_token"]


@pytest.mark.parametrize(
    ("model", "custom_llm_provider", "prompt_tokens", "input_rate", "cache_read_rate", "output_rate"),
    [
        ("claude-haiku-5-5", "anthropic", 100_000, 1e-07, 1e-08, 5e-07),
        ("claude-haiku-5-5", "anthropic", 100_001, 5e-07, 5e-08, 2.5e-06),
    ],
)
def test_generic_cost_per_token_claude_haiku_5_5_prompt_length_tiers(
    _local_model_cost_map: None,
    model: str,
    custom_llm_provider: str,
    prompt_tokens: int,
    input_rate: float,
    cache_read_rate: float,
    output_rate: float,
) -> None:
    """Claude Haiku 5.5 bills every token at 5x the base rates once the prompt is over 100,000 tokens."""
    cached_tokens: Final = 10_000
    completion_tokens: Final = 1_000
    usage: Final = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=cached_tokens),
    )

    prompt_cost, completion_cost = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider=custom_llm_provider,
    )

    assert prompt_cost == pytest.approx((prompt_tokens - cached_tokens) * input_rate + cached_tokens * cache_read_rate)
    assert completion_cost == pytest.approx(completion_tokens * output_rate)


@pytest.mark.parametrize(("prompt_tokens", "twelve_hour_rate"), [(10_000, 7e-6), (300_000, 14e-6)])
def test_generic_cost_per_token_prices_ultrafast_12h_cache_writes_at_the_ultrafast_rate(
    prompt_tokens: int, twelve_hour_rate: float
) -> None:
    model_info: Final[ModelInfo] = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "input_cost_per_token_ultrafast": 5e-6,
        "cache_creation_input_token_cost": 2e-6,
        "cache_creation_input_token_cost_ultrafast": 3e-6,
        "cache_creation_input_token_cost_above_12hr": 4e-6,
        "cache_creation_input_token_cost_above_12hr_ultrafast": 7e-6,
        "cache_creation_input_token_cost_above_12hr_above_272k_tokens": 8e-6,
        "cache_creation_input_token_cost_above_12hr_above_272k_tokens_ultrafast": 14e-6,
    }
    usage: Final = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=0,
        total_tokens=prompt_tokens,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cache_creation_tokens=5_000,
            cache_creation_token_details=CacheCreationTokenDetails(
                ephemeral_30m_input_tokens=3_000, ephemeral_12h_input_tokens=2_000
            ),
        ),
    )

    prompt_cost, _ = generic_cost_per_token(
        model="test-ultrafast-12h-cache-write",
        usage=usage,
        custom_llm_provider="openai",
        service_tier="ultrafast",
        model_info=model_info,
    )

    assert prompt_cost == pytest.approx(
        (prompt_tokens - 5_000) * model_info["input_cost_per_token_ultrafast"]
        + 3_000 * model_info["cache_creation_input_token_cost_ultrafast"]
        + 2_000 * twelve_hour_rate
    )


def test_tier_request_without_tier_pricing_keeps_the_standard_reasoning_rate():
    model_info = {
        "input_cost_per_token": 1e-06,
        "output_cost_per_token": 4e-06,
        "output_cost_per_reasoning_token": 6e-06,
    }
    usage = Usage(
        prompt_tokens=100,
        completion_tokens=1_000,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=600),
    )

    _, completion_cost = generic_cost_per_token(
        model="synthetic-model",
        usage=usage,
        custom_llm_provider="openai",
        service_tier="priority",
        model_info=model_info,
    )

    assert completion_cost == pytest.approx(400 * 4e-06 + 600 * 6e-06, rel=1e-9)


def test_generic_cost_per_token_bills_reasoning_nested_in_text_tokens_once(_local_model_cost_map: None) -> None:
    """Realtime usage counts reasoning inside text_tokens, so reasoning is not billed on top.

    Upstream also checks ``get_token_type_cost_breakdown(...).reasoning_cost``; literllm has no
    token-type breakdown (D7), so that one assertion is left out.
    """
    model = "gpt-realtime-2.1-mini"
    usage = Usage(
        prompt_tokens=346,
        completion_tokens=29,
        total_tokens=375,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            text_tokens=152, image_tokens=194, audio_tokens=0, cached_tokens=128
        ),
        completion_tokens_details=CompletionTokensDetailsWrapper(text_tokens=29, audio_tokens=0, reasoning_tokens=19),
    )

    prompt_cost, completion_cost = generic_cost_per_token(model=model, usage=usage, custom_llm_provider="openai")

    info = _get_model_info(model=model, custom_llm_provider="openai")
    assert completion_cost == pytest.approx(29 * info["output_cost_per_token"])
    assert prompt_cost == pytest.approx(
        24 * info["input_cost_per_token"]
        + 128 * info["cache_read_input_token_cost"]
        + 194 * info["input_cost_per_image_token"]
    )


@pytest.mark.parametrize("details_as_dict", [True, False])
def test_image_response_input_image_tokens_priced_at_image_rate(details_as_dict):
    """Image input tokens are priced at input_cost_per_image_token even when the details are a plain dict."""
    mock_model_info = {
        "input_cost_per_token": 5e-6,
        "input_cost_per_image_token": 8e-6,
        "output_cost_per_image_token": 3e-5,
    }

    input_details = {"text_tokens": 19, "image_tokens": 512}
    image_response = ImageResponse(data=[ImageObject(b64_json="x")])
    image_response.usage = Usage(
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=689,
        input_tokens=531,
        input_tokens_details=(input_details if details_as_dict else ImageUsageInputTokensDetails(**input_details)),
        output_tokens=158,
        output_tokens_details={"image_tokens": 158, "text_tokens": 0},
    )

    cost = calculate_image_response_cost_from_usage(
        model="gpt-image-2",
        image_response=image_response,
        custom_llm_provider="openai",
        model_info=mock_model_info,
    )

    expected = 19 * 5e-6 + 512 * 8e-6 + 158 * 3e-5
    assert cost is not None
    assert round(cost, 12) == round(expected, 12)


@pytest.mark.parametrize(
    "base_model,dated_model",
    [
        ("gpt-5.5", "gpt-5.5-2026-04-23"),
        ("gpt-5.5-pro", "gpt-5.5-pro-2026-04-23"),
    ],
)
def test_gpt55_dated_variants_match_base_reasoning_effort_capabilities(_local_model_cost_map, base_model, dated_model):
    """Dated snapshots carry the same reasoning_effort capability flags as their base alias."""
    base = _MC[base_model]
    dated = _MC[dated_model]

    for flag in (
        "supports_none_reasoning_effort",
        "supports_minimal_reasoning_effort",
        "supports_xhigh_reasoning_effort",
    ):
        assert dated.get(flag) == base.get(flag)


def test_generic_cost_per_token_bills_cache_reads_at_input_rate_when_no_cache_read_rate() -> None:
    model_info: ModelInfo = {
        "key": "bare-model",
        "max_tokens": None,
        "max_input_tokens": None,
        "max_output_tokens": None,
        "input_cost_per_token": 2.4e-7,
        "output_cost_per_token": 9.7e-7,
        "litellm_provider": "bedrock",
        "mode": "chat",
        "supported_openai_params": None,
    }
    usage = Usage(
        prompt_tokens=12928,
        completion_tokens=380,
        total_tokens=13308,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=12288),
    )

    prompt_cost, completion_cost = generic_cost_per_token(
        model="bare-model",
        usage=usage,
        custom_llm_provider="bedrock",
        model_info=model_info,
    )

    assert prompt_cost == pytest.approx(12928 * 2.4e-7)
    assert completion_cost == pytest.approx(380 * 9.7e-7)


def test_generic_cost_per_token_bills_cache_creation_at_the_input_rate_without_a_write_price():
    """A row with no cache-write price bills reported cache creation tokens at the input rate, never at 0."""
    model_info = {
        "input_cost_per_token": 2e-7,
        "output_cost_per_token": 1.25e-6,
        "cache_read_input_token_cost": 2e-8,
    }
    usage = Usage(
        prompt_tokens=7336,
        completion_tokens=23,
        total_tokens=7359,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=0, cache_creation_tokens=7333),
    )

    prompt_cost, completion_cost = generic_cost_per_token(
        model="custom-priced-deployment", usage=usage, custom_llm_provider="azure", model_info=model_info
    )

    assert prompt_cost == pytest.approx(7336 * 2e-7)
    assert completion_cost == pytest.approx(23 * 1.25e-6)
