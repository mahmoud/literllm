"""Ported from litellm tests/unit/llms/anthropic/test_anthropic_reasoning_effort.py."""

import pytest

from literllm import BadRequestError
from literllm.providers import anthropic


def _mapped(params, model):
    return anthropic._map_params(model, params)[0]


@pytest.mark.parametrize(
    "model, expected",
    [
        ("claude-sonnet-5", {"type": "disabled"}),
        ("claude-opus-5", {"type": "disabled"}),
        ("claude-haiku-5-5", {"type": "disabled"}),
        ("claude-haiku-4-5", None),
        ("claude-sonnet-5-5", None),
        ("claude-opus-5-5", None),
        ("claude-fable-5", None),
        ("claude-mythos-5", None),
    ],
)
def test_none_disables_only_optional_default_thinking(model, expected):
    mapped = _mapped({"reasoning_effort": "none"}, model)
    assert mapped.get("thinking") == expected
    assert "output_config" not in mapped


@pytest.mark.parametrize("effort", [None, "bogus"])
def test_default_thinking_preserves_absent_and_invalid_effort(effort):
    if effort is None:
        assert "thinking" not in _mapped({"reasoning_effort": effort}, "claude-sonnet-5")
    else:
        with pytest.raises(BadRequestError, match="Invalid reasoning_effort"):
            _mapped({"reasoning_effort": effort}, "claude-sonnet-5")


class TestMapReasoningEffort:
    def test_none_returns_none_for_opus_4_6(self):
        assert "thinking" not in _mapped({"reasoning_effort": None}, "claude-opus-4-6")

    def test_none_returns_none_for_other_models(self):
        assert "thinking" not in _mapped({"reasoning_effort": None}, "claude-4-sonnet-20250514")

    def test_opus_4_6_returns_adaptive_for_low(self):
        assert anthropic._map_reasoning_effort("low", "claude-opus-4-6")["type"] == "adaptive"

    def test_opus_4_6_returns_adaptive_for_high(self):
        assert anthropic._map_reasoning_effort("high", "claude-opus-4-6")["type"] == "adaptive"

    @pytest.mark.parametrize("effort", ["low", "medium", "high"])
    def test_adaptive_mapping_requests_summarized_display(self, effort):
        assert anthropic._map_reasoning_effort(effort, "claude-opus-4-6")["display"] == "summarized"

    def test_other_model_low_returns_enabled_with_budget(self):
        result = anthropic._map_reasoning_effort("low", "claude-4-sonnet-20250514")
        assert result["type"] == "enabled"
        assert "budget_tokens" in result

    def test_other_model_high_returns_enabled_with_budget(self):
        result = anthropic._map_reasoning_effort("high", "claude-4-sonnet-20250514")
        assert result["type"] == "enabled"
        assert "budget_tokens" in result

    def test_none_string_returns_none_for_opus_4_6(self):
        assert anthropic._map_reasoning_effort("none", "claude-opus-4-6") is None

    def test_none_string_returns_none_for_other_models(self):
        assert anthropic._map_reasoning_effort("none", "claude-4-sonnet-20250514") is None
