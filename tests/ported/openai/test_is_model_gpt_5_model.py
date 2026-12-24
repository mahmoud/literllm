"""Ported from litellm 1.113.3 tests/unit/llms/openai/test_is_model_gpt_5_model.py.

literllm's openai provider classifies a model as gpt-5 family the way litellm's
``OpenAIGPT5Config.is_openai_gpt_5_model`` does for ``custom_llm_provider="openai"``:
a chat-latest name counts only when OpenAI's catalogue lists it. Rows for other
providers (azure, azure_ai) and chat-latest gateway aliases OpenAI does not serve
are dropped (D1).
"""

import pytest

from literllm.providers import openai

GPT5_MODELS = [
    "gpt-6-astra",
    "openai/gpt-6-astra",
    "gpt-5",
    "gpt-5.1",
    "gpt-5.2",
    "gpt-5.3",
    "gpt-5.4",
    "gpt-5.5",
    "gpt-5.5-pro",
    "gpt-5.5-2026-04-23",
    "gpt-5.5-pro-2026-04-23",
    "gpt-5.6",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
    "gpt-5.1-chat",
    "gpt-5.2-chat",
    "gpt-5.3-chat",
    "gpt-5.2-chat-latest",
    "gpt-5.1-codex",
    "gpt-5.1-codex-mini",
    "gpt-5.1-mini",
    "gpt-5-nano",
    "gpt-5-mini",
    "gpt-5-codex",
    "chat-latest",
]

NON_GPT5_MODELS = [
    "gpt-5-chat",
    "gpt-5-chat-latest",
    "gpt-5-chat-2025-08-07",
    "ft:gpt-5-chat-latest:org:abc",
    "my-custom-gpt-5-chat",
    "openai/ft:gpt-5-chat-latest:org:abc",
    "gpt-4",
    "gpt-4o",
    "gpt-4-turbo",
    "gpt-3.5-turbo",
    "o1",
    "o3",
    "o3-mini",
]


class TestOpenAIGPT5ConfigIsModelGpt5Model:
    @pytest.mark.parametrize("model", GPT5_MODELS)
    def test_gpt5_models_are_classified_as_gpt5(self, model: str):
        assert openai._is_gpt5(model), f"Expected '{model}' to be classified as a GPT-5 model"

    @pytest.mark.parametrize("model", NON_GPT5_MODELS)
    def test_non_gpt5_models_are_not_classified_as_gpt5(self, model: str):
        assert not openai._is_gpt5(model), f"Expected '{model}' NOT to be classified as a GPT-5 model"

    def test_versioned_chat_models_are_not_excluded_by_prefix(self):
        for model in ["gpt-5.1-chat", "gpt-5.2-chat", "gpt-5.3-chat"]:
            assert openai._is_gpt5(model), f"Regression: '{model}' was incorrectly excluded from GPT-5 path"

    def test_gpt5_chat_family_is_excluded(self):
        for model in ["gpt-5-chat", "gpt-5-chat-latest", "gpt-5-chat-2025-08-07"]:
            assert not openai._is_gpt5(model)

    @pytest.mark.parametrize("model", ["ft:gpt-5-chat-latest:org:abc", "my-custom-gpt-5-chat"])
    def test_gpt5_chat_aliases_keep_non_default_temperature(self, model: str):
        req = openai.chat_request(
            model,
            [{"role": "user", "content": "hi"}],
            {"temperature": 0.7},
            api_key="test-key",
            api_base="https://api.openai.com/v1",
            stream=False,
        )
        assert req.json["temperature"] == 0.7, f"chat completions dropped or rejected temperature for '{model}'"
