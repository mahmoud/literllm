"""Ported from litellm 1.113.3 tests/unit/litellm_core_utils/llm_cost_calc/test_openai_cache_write_cost.py.

OpenAI reports cache writes as ``prompt_tokens_details.cache_write_tokens``;
they bill at the cache-creation rate, including its tier and long-context keys.
"""

import pytest

import literllm
from literllm import cost as _cost
from literllm.types import Usage

MODEL = "gpt-5.6"


def _openai_chat_usage(prompt_tokens, cache_write_tokens, completion_tokens):
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details={"cached_tokens": 0, "cache_write_tokens": cache_write_tokens},
    )


def test_openai_cache_write_tokens_billed_at_the_cache_creation_rate():
    rates = literllm.model_cost[MODEL]
    input_rate = rates["input_cost_per_token"]
    cache_write_rate = rates["cache_creation_input_token_cost"]
    output_rate = rates["output_cost_per_token"]
    assert cache_write_rate > input_rate

    prompt_tokens = 12317
    cache_write_tokens = 12314
    fresh_tokens = prompt_tokens - cache_write_tokens
    completion_tokens = 5

    prompt_cost, completion_cost = literllm.cost_per_token(
        model=MODEL,
        custom_llm_provider="openai",
        usage_object=_openai_chat_usage(prompt_tokens, cache_write_tokens, completion_tokens),
    )

    assert prompt_cost == pytest.approx(fresh_tokens * input_rate + cache_write_tokens * cache_write_rate)
    assert completion_cost == pytest.approx(completion_tokens * output_rate)
    assert prompt_cost > prompt_tokens * input_rate


@pytest.mark.parametrize(
    "service_tier,prompt_tokens,rate_key",
    [
        (None, 100000, "cache_creation_input_token_cost"),
        ("priority", 100000, "cache_creation_input_token_cost_priority"),
        ("flex", 100000, "cache_creation_input_token_cost_flex"),
        (None, 300000, "cache_creation_input_token_cost_above_272k_tokens"),
    ],
)
def test_tiered_cache_creation_rates_are_registered_and_billed(service_tier, prompt_tokens, rate_key):
    model_info = _cost._info(MODEL, "openai")
    tiered_rate = literllm.model_cost[MODEL][rate_key]
    assert model_info.get(rate_key) == tiered_rate

    cache_write_tokens = prompt_tokens - 1000
    fresh_tokens = 1000
    input_rate_key = {
        "cache_creation_input_token_cost": "input_cost_per_token",
        "cache_creation_input_token_cost_priority": "input_cost_per_token_priority",
        "cache_creation_input_token_cost_flex": "input_cost_per_token_flex",
        "cache_creation_input_token_cost_above_272k_tokens": "input_cost_per_token_above_272k_tokens",
    }[rate_key]
    input_rate = literllm.model_cost[MODEL][input_rate_key]

    prompt_cost, _ = literllm.cost_per_token(
        model=MODEL,
        custom_llm_provider="openai",
        usage_object=_openai_chat_usage(prompt_tokens, cache_write_tokens, completion_tokens=100),
        service_tier=service_tier,
    )

    assert prompt_cost == pytest.approx(fresh_tokens * input_rate + cache_write_tokens * tiered_rate)
