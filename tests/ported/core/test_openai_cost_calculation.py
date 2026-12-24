"""Ported from litellm 1.113.3 tests/unit/llms/openai/test_cost_calculation.py (per-second transcription)."""

import pytest

from literllm import cost as _cost


def cost_per_second(model_info, duration):
    return _cost._transcription_seconds_cost(model_info, duration)


def _stt(**pricing):
    return {"mode": "audio_transcription", "litellm_provider": "openai", **pricing}


def test_input_rate_bills_when_output_rate_is_zero():
    prompt_cost, completion_cost = cost_per_second(
        _stt(input_cost_per_second=5e-05, output_cost_per_second=0.0), duration=300.0
    )
    assert prompt_cost == pytest.approx(0.015)
    assert completion_cost == 0.0


def test_output_rate_takes_precedence_when_both_are_billable():
    prompt_cost, completion_cost = cost_per_second(
        _stt(input_cost_per_second=1e-04, output_cost_per_second=1e-04), duration=10.0
    )
    assert prompt_cost + completion_cost == pytest.approx(1e-03)


def test_output_rate_alone_still_bills():
    prompt_cost, completion_cost = cost_per_second(_stt(output_cost_per_second=3e-05), duration=60.0)
    assert prompt_cost == 0.0
    assert completion_cost == pytest.approx(1.8e-03)


@pytest.mark.parametrize("model, provider", [("deepgram/nova-3", "deepgram"), ("whisper-1", "openai")])
def test_shipped_per_second_models_bill_a_non_zero_cost(model, provider):
    prompt_cost, completion_cost = cost_per_second(_cost._info(model, provider), duration=60.0)
    assert prompt_cost + completion_cost > 0.0
