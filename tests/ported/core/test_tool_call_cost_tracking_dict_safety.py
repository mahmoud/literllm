"""Ported from litellm 1.113.3 tests/unit/litellm_core_utils/llm_cost_calc/test_tool_call_cost_tracking_dict_safety.py. Expected values are litellm's."""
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


def PromptTokensDetailsWrapper(**kw):
    return kw


CompletionTokensDetailsWrapper = PromptTokensDetailsWrapper
ModelInfo = dict


def generic_cost_per_token(model, usage, custom_llm_provider, service_tier=None, model_info=None):
    return _cost._generic(model, usage, custom_llm_provider, service_tier, entry=model_info)


def get_web_search_requests(server_tool_use):
    return _cost._web_search_requests({"server_tool_use": server_tool_use})



class _UsageWithDictServerToolUse:
    """
    Tiny stand-in that mimics the broken streaming-rebuild shape:
    ``server_tool_use`` is a plain dict.
    """

    def __init__(self, server_tool_use):
        self.server_tool_use = server_tool_use
        self.prompt_tokens_details = None


def test_get_web_search_requests_handles_none():
    assert get_web_search_requests(None) is None


def test_get_web_search_requests_handles_dict():
    assert get_web_search_requests({"web_search_requests": 5}) == 5


def test_get_web_search_requests_handles_dict_missing_key():
    assert get_web_search_requests({}) is None


def test_get_web_search_requests_handles_pydantic():
    stu = ServerToolUse(web_search_requests=7)
    assert get_web_search_requests(stu) == 7


def test_get_web_search_requests_handles_pydantic_with_none_value():
    stu = ServerToolUse()
    assert get_web_search_requests(stu) is None


class _UsageWithDictServerToolUse:
    def __init__(self, server_tool_use):
        self.server_tool_use = server_tool_use


def response_object_includes_web_search_call(response_object, usage):
    """literllm's gate: a priced OpenAI search is billed only when the response or usage shows one."""
    entry = {"search_context_cost_per_query": {"search_context_size_medium": 0.01}}
    return _cost._built_in_tools_cost(entry, "openai", response_object, usage) > 0


def test_response_object_includes_web_search_call_with_dict_server_tool_use():
    usage = _UsageWithDictServerToolUse({"web_search_requests": 2})
    assert response_object_includes_web_search_call(response_object=ModelResponse(), usage=usage) is True


def test_response_object_includes_web_search_call_with_pydantic_server_tool_use():
    usage = _UsageWithDictServerToolUse(ServerToolUse(web_search_requests=2))
    assert response_object_includes_web_search_call(response_object=ModelResponse(), usage=usage) is True


def test_response_object_includes_web_search_call_with_none_server_tool_use():
    usage = _UsageWithDictServerToolUse(None)
    assert response_object_includes_web_search_call(response_object=ModelResponse(), usage=usage) is False
