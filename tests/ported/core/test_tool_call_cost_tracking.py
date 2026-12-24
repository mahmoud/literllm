"""Ported from litellm 1.113.3 tests/unit/litellm_core_utils/llm_cost_calc/test_tool_call_cost_tracking.py.

Upstream calls ``StandardBuiltInToolCostTracking``; literllm prices built-in
tools in ``cost._built_in_tools_cost`` (entry, provider, response, usage,
web_search_options), which ``completion_cost`` and ``_hidden_params`` add to the
token cost.
"""

import pytest

from literllm import cost as _cost
from literllm.providers import anthropic
from literllm.types import ModelResponse, ServerToolUse, Usage


def _searched(model="gpt-4o-search-preview"):
    """A chat response that cites a web result, the signal litellm reads for an OpenAI search."""
    return ModelResponse(
        model=model,
        choices=[
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "x",
                    "annotations": [{"type": "url_citation", "url_citation": {"url": "https://example.com"}}],
                },
            }
        ],
    )


def _web_search_cost(size):
    info = _cost._info("gpt-4o-search-preview", "openai")
    return info, _cost._built_in_tools_cost(info, "openai", _searched(), None, {"search_context_size": size})


def test_web_search_cost_low():
    info, cost = _web_search_cost("low")
    assert cost == info["search_context_cost_per_query"]["search_context_size_low"]


def test_web_search_cost_medium():
    info, cost = _web_search_cost("medium")
    assert cost == info["search_context_cost_per_query"]["search_context_size_medium"]


def test_web_search_cost_high():
    info, cost = _web_search_cost("high")
    assert cost == info["search_context_cost_per_query"]["search_context_size_high"]


def test_none_inputs():
    # the file-search half is a Responses API tool: reserved capability openai_responses
    assert _cost._built_in_tools_cost({}, "openai", None, None, None) == 0.0


def test_get_cost_for_built_in_tools_web_search():
    info = _cost._info("gpt-4", "openai")
    cost = _cost._built_in_tools_cost(info, "openai", None, None, {"search_context_size": "medium"})
    assert isinstance(cost, float)


def test_anthropic_web_search_zero_requests_from_raw_response_charges_zero():
    """A reply reporting zero web search requests prices the search at zero, not the medium-tier fee."""
    model = "claude-sonnet-4-6"
    raw_response = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 50, "server_tool_use": {"web_search_requests": 0}},
    }
    response = anthropic.chat_response(model, raw_response, messages=[], params={})
    info = _cost._info(model, "anthropic")
    assert _cost._built_in_tools_cost(info, "anthropic", response, response.usage) == 0.0


def test_anthropic_response_usage_block_preserves_server_tool_use():
    raw_response = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 50, "server_tool_use": {"web_search_requests": 2}},
    }
    response = anthropic.chat_response("claude-sonnet-4-6", raw_response, messages=[], params={})
    assert response.usage.server_tool_use.web_search_requests == 2


def test_gemini_combined_search_and_maps_costs_are_additive():
    model = "gemini/gemini-3.5-flash"
    info = _cost._info(model, "gemini")
    search_rate = info["search_context_cost_per_query"]["search_context_size_medium"]
    maps_rate = info["google_maps_grounding_cost_per_query"]
    usage = Usage(
        prompt_tokens=15,
        completion_tokens=100,
        total_tokens=115,
        prompt_tokens_details={"text_tokens": 15, "web_search_requests": 2, "google_maps_grounding_requests": 1},
    )
    assert _cost._built_in_tools_cost(info, "gemini", None, usage) == pytest.approx(search_rate * 2 + maps_rate)


@pytest.mark.parametrize(
    "kwargs",
    [{"tools": 5}, {"web_search_options": None}, {"web_search_options": 5}],
    ids=["int_tools", "null_web_search_options", "int_web_search_options"],
)
def test_built_in_tool_lookups_ignore_malformed_request_values(kwargs):
    """A malformed value reads as no web search options: the default (medium) per-call price."""
    info = _cost._info("gpt-4o-search-preview", "openai")
    cost = _cost._built_in_tools_cost(info, "openai", _searched(), None, kwargs.get("web_search_options"))
    assert cost == info["search_context_cost_per_query"]["search_context_size_medium"]
