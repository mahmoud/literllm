"""Ported from litellm 1.113.3 tests/unit/llms/gemini/test_cost_calculator.py. Expected values are litellm's."""

import pytest

import literllm
from literllm import cost as _cost
from literllm.types import ModelResponse, ServerToolUse, Usage


def cost_per_web_search_request(usage, model_info):
    return _cost._built_in_tools_cost(model_info, "gemini", None, usage)


def cost_per_google_maps_grounding_request(usage, model_info):
    return _cost._built_in_tools_cost(model_info, "gemini", None, usage)


def _make_usage(web_search_requests):
    return Usage(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        prompt_tokens_details={"web_search_requests": web_search_requests},
    )


def test_per_query_billing():
    model_info = {
        "key": "gemini/gemini-3-flash-preview",
        "web_search_billing_unit": "per_query",
        "search_context_cost_per_query": {"search_context_size_medium": 0.014},
    }
    assert cost_per_web_search_request(usage=_make_usage(3), model_info=model_info) == pytest.approx(0.014 * 3)


def test_per_prompt_billing():
    model_info = {
        "key": "gemini/gemini-2.5-flash",
        "search_context_cost_per_query": {"search_context_size_medium": 0.035},
    }
    assert cost_per_web_search_request(usage=_make_usage(3), model_info=model_info) == pytest.approx(0.035)


def test_default_billing_unit_is_per_prompt():
    model_info = {"key": "gemini/gemini-2.0-flash"}
    assert cost_per_web_search_request(usage=_make_usage(2), model_info=model_info) == pytest.approx(0.035)


def test_zero_requests():
    model_info = {"key": "gemini/gemini-3-flash-preview", "web_search_billing_unit": "per_query"}
    assert cost_per_web_search_request(usage=_make_usage(0), model_info=model_info) == 0.0


def test_no_usage_details():
    model_info = {"key": "gemini/gemini-3-flash-preview"}
    usage = Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150)
    assert cost_per_web_search_request(usage=usage, model_info=model_info) == 0.0


def _make_server_tool_use_usage(web_search_requests):
    return Usage(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        server_tool_use=ServerToolUse(web_search_requests=web_search_requests),
    )


def test_server_tool_use_fallback_per_query_billing():
    model_info = {
        "key": "gemini/gemini-3-flash-preview",
        "web_search_billing_unit": "per_query",
        "search_context_cost_per_query": {"search_context_size_medium": 0.014},
    }
    assert cost_per_web_search_request(usage=_make_server_tool_use_usage(3), model_info=model_info) == pytest.approx(
        0.014 * 3
    )


def test_server_tool_use_fallback_per_prompt_clamps_to_one():
    model_info = {
        "key": "gemini/gemini-2.5-flash",
        "search_context_cost_per_query": {"search_context_size_medium": 0.035},
    }
    assert cost_per_web_search_request(usage=_make_server_tool_use_usage(4), model_info=model_info) == pytest.approx(
        0.035
    )


def test_prompt_tokens_details_take_precedence_over_server_tool_use():
    model_info = {
        "key": "gemini/gemini-3-flash-preview",
        "web_search_billing_unit": "per_query",
        "search_context_cost_per_query": {"search_context_size_medium": 0.014},
    }
    usage = Usage(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        prompt_tokens_details={"web_search_requests": 2},
        server_tool_use=ServerToolUse(web_search_requests=5),
    )
    assert cost_per_web_search_request(usage=usage, model_info=model_info) == pytest.approx(0.014 * 2)


def _make_maps_usage(n):
    return Usage(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        prompt_tokens_details={"google_maps_grounding_requests": n},
    )


def test_maps_per_query_billing():
    model_info = {
        "key": "gemini/gemini-3.5-flash",
        "web_search_billing_unit": "per_query",
        "google_maps_grounding_cost_per_query": 0.014,
    }
    assert cost_per_google_maps_grounding_request(usage=_make_maps_usage(3), model_info=model_info) == pytest.approx(
        0.014 * 3
    )


def test_maps_per_prompt_billing_clamps_to_one():
    model_info = {"key": "gemini/gemini-2.5-flash", "google_maps_grounding_cost_per_query": 0.025}
    assert cost_per_google_maps_grounding_request(usage=_make_maps_usage(3), model_info=model_info) == pytest.approx(
        0.025
    )


def test_maps_default_rate_per_query():
    model_info = {"key": "gemini/gemini-3.9-flash", "web_search_billing_unit": "per_query"}
    assert cost_per_google_maps_grounding_request(usage=_make_maps_usage(2), model_info=model_info) == pytest.approx(
        0.014 * 2
    )


def test_maps_default_rate_per_prompt():
    model_info = {"key": "gemini/gemini-2.6-flash"}
    assert cost_per_google_maps_grounding_request(usage=_make_maps_usage(2), model_info=model_info) == pytest.approx(
        0.025
    )


def test_maps_zero_requests():
    model_info = {"key": "gemini/gemini-3.5-flash", "web_search_billing_unit": "per_query"}
    assert cost_per_google_maps_grounding_request(usage=_make_maps_usage(0), model_info=model_info) == 0.0


def test_maps_no_usage_details():
    usage = Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150)
    model_info = {"key": "gemini/gemini-3.5-flash"}
    assert cost_per_google_maps_grounding_request(usage=usage, model_info=model_info) == 0.0


@pytest.mark.parametrize(
    "traffic_type, expected_service_tier",
    [
        ("ON_DEMAND", None),
        ("ON_DEMAND_PRIORITY", "priority"),
        ("FLEX", "flex"),
        ("BATCH", "flex"),
        ("ON_DEMAND_FLEX", "flex"),
        ("on_demand_flex", "flex"),
        (None, None),
        ("SOMETHING_UNKNOWN", None),
    ],
)
def test_map_traffic_type_to_service_tier(traffic_type, expected_service_tier):
    """The billed tier literllm derives from Gemini's usageMetadata.trafficType."""
    response = ModelResponse(model="gemini/gemini-2.5-flash")
    response._hidden_params = {"provider_specific_fields": {"traffic_type": traffic_type}}
    served = _cost._served_tier(response, None)
    assert _cost._billable_tier(None, served) == expected_service_tier


@pytest.mark.parametrize(
    "alias,target",
    [
        ("gemini/gemini-flash-latest", "gemini/gemini-3.8-flash"),
        ("gemini/gemini-flash-lite-latest", "gemini/gemini-3.5-flash-lite"),
        ("gemini/gemini-pro-latest", "gemini/gemini-3.1-pro-preview"),
    ],
)
def test_latest_aliases_cost_the_same_as_their_current_target(alias, target):
    def cost_of(model):
        response = ModelResponse(
            model=model,
            usage=Usage(
                prompt_tokens=1_000,
                completion_tokens=500,
                total_tokens=1_500,
                prompt_tokens_details={"cached_tokens": 400},
            ),
        )
        response._hidden_params = {"custom_llm_provider": "gemini"}
        return literllm.completion_cost(response)

    alias_cost = cost_of(alias)
    assert alias_cost == pytest.approx(cost_of(target))
    assert alias_cost > 0


@pytest.mark.parametrize(
    "prefixed,bare",
    [
        ("gemini/gemini-flash-latest", "gemini-flash-latest"),
        ("gemini/gemini-flash-lite-latest", "gemini-flash-lite-latest"),
    ],
)
def test_flash_latest_alias_spellings_price_identically(prefixed, bare):
    for cost_key in ("input_cost_per_token", "output_cost_per_token", "cache_read_input_token_cost"):
        assert literllm.model_cost[prefixed][cost_key] == literllm.model_cost[bare][cost_key]
