"""Ported from litellm 1.113.3 tests/unit/llms/anthropic/test_cost_calculation_dict_safety.py.

``server_tool_use`` may be a dict or a ``ServerToolUse``; both price the same.
"""

import pytest

from literllm import cost as _cost
from literllm.types import ServerToolUse


class _UsageWithServerToolUse:
    def __init__(self, server_tool_use):
        self.server_tool_use = server_tool_use


def get_web_search_requests(server_tool_use):
    return _cost._web_search_requests({"server_tool_use": server_tool_use})


def get_cost_for_anthropic_web_search(model_info, usage):
    return _cost._built_in_tools_cost(model_info, "anthropic", None, usage)


def _make_model_info(cost_per_query=0.01):
    return {
        "search_context_cost_per_query": {
            "search_context_size_low": cost_per_query,
            "search_context_size_medium": cost_per_query,
            "search_context_size_high": cost_per_query,
        }
    }


def test_get_web_search_requests_handles_none():
    assert get_web_search_requests(None) is None


def test_get_web_search_requests_handles_dict():
    assert get_web_search_requests({"web_search_requests": 4}) == 4


def test_get_web_search_requests_handles_dict_missing_key():
    assert get_web_search_requests({}) is None


def test_get_web_search_requests_handles_pydantic():
    assert get_web_search_requests(ServerToolUse(web_search_requests=2)) == 2


def test_get_cost_for_anthropic_web_search_with_dict_server_tool_use():
    usage = _UsageWithServerToolUse({"web_search_requests": 3})
    assert get_cost_for_anthropic_web_search(model_info=_make_model_info(0.01), usage=usage) == pytest.approx(0.03)


def test_get_cost_for_anthropic_web_search_with_pydantic_server_tool_use():
    usage = _UsageWithServerToolUse(ServerToolUse(web_search_requests=3))
    assert get_cost_for_anthropic_web_search(model_info=_make_model_info(0.01), usage=usage) == pytest.approx(0.03)


def test_get_cost_for_anthropic_web_search_with_none_server_tool_use():
    usage = _UsageWithServerToolUse(None)
    assert get_cost_for_anthropic_web_search(model_info=_make_model_info(0.01), usage=usage) == 0.0


def test_get_cost_for_anthropic_web_search_with_no_usage():
    assert get_cost_for_anthropic_web_search(model_info=_make_model_info(0.01), usage=None) == 0.0
