"""Ported from litellm 1.113.3 tests/unit/llms/openai/transcriptions/test_transcription_duration_hidden.py.

litellm's cost tests patch ``cost_per_second`` and check the duration it gets;
the ports check the cost, which is that duration times the model's per-second
rate. The Azure row is dropped (D1).
"""

import pytest

import literllm
from literllm.providers import openai
from literllm.types import TranscriptionResponse


class TestDiarizedJsonUsageParsing:
    def test_fractional_duration_seconds_does_not_raise(self):
        response_object = {
            "text": "speaker_1: Olá",
            "task": "transcribe",
            "duration": 295.8,
            "segments": [
                {"id": "seg_001", "speaker": "speaker_1", "start": 0.0, "end": 1.0, "text": "Olá",
                 "type": "transcript.text.segment"}
            ],
            "usage": {"type": "duration", "seconds": 295.8},
        }
        result = openai.stt_response("gpt-4o-transcribe-diarize", response_object)
        assert result.usage["type"] == "duration"
        assert result.usage["seconds"] == 295.8


    def test_usage_duration_object_accepts_float_seconds(self):
        assert TranscriptionResponse(text="x", usage={"type": "duration", "seconds": 295.8}).usage["seconds"] == 295.8


class TestTranscriptionDurationNotInResponseBody:
    def test_convert_dict_stores_internal_duration_in_hidden_params(self):
        import io
        import wave

        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(b"\x00\x00" * 100000)
        result = openai.stt_response("whisper-1", {"text": "Hello world"}, file=("a.wav", buf.getvalue(), None))
        assert result._hidden_params["audio_transcription_duration"] == 12.5
        assert not hasattr(result, "_audio_transcription_duration")
        assert "duration" not in result.model_dump()

    def test_convert_dict_preserves_provider_duration(self):
        result = openai.stt_response(
            "whisper-1", {"text": "Hello world", "language": "en", "duration": 42.7, "segments": []}
        )
        assert result.duration == 42.7

    def test_plain_json_response_has_no_duration(self):
        result = openai.stt_response("whisper-1", {"text": "Four score and seven years ago"})
        assert getattr(result, "duration", None) is None


def _rate(model):
    return literllm.model_cost[model]["input_cost_per_second"]


class TestCostCalculatorReadsDurationFromHiddenParams:
    def test_completion_cost_prefers_provider_usage_duration_over_measured_duration(self):
        response = TranscriptionResponse(text="test", usage={"type": "duration", "seconds": 60.0})
        response._hidden_params = {
            "audio_transcription_duration": 17.5,
            "custom_llm_provider": "openai",
            "model": "gpt-transcribe",
        }
        assert literllm.completion_cost(response) == pytest.approx(60.0 * _rate("gpt-transcribe"))

    @pytest.mark.parametrize(("model", "provider"), [("gpt-transcribe", "openai")])
    def test_gpt_transcribe_provider_usage_duration_costs_without_local_decode(self, model, provider):
        response = TranscriptionResponse(text="test", usage={"type": "duration", "seconds": 60.0})
        response._hidden_params = {"custom_llm_provider": provider, "model": model}
        assert literllm.completion_cost(response) == pytest.approx(60.0 * _rate(model))

    def test_completion_cost_uses_hidden_params_duration(self):
        response = TranscriptionResponse(text="test")
        response._hidden_params = {
            "audio_transcription_duration": 17.5,
            "model": "whisper-1",
            "custom_llm_provider": "openai",
        }
        assert literllm.completion_cost(response) == pytest.approx(17.5 * _rate("whisper-1"))

    def test_completion_cost_falls_back_to_response_duration(self):
        response = TranscriptionResponse(text="test")
        response._hidden_params = {"model": "whisper-1", "custom_llm_provider": "openai"}
        response.duration = 42.7
        assert literllm.completion_cost(response) == pytest.approx(42.7 * _rate("whisper-1"))

    def test_completion_cost_defaults_to_zero_duration(self):
        response = TranscriptionResponse(text="test")
        response._hidden_params = {"model": "whisper-1", "custom_llm_provider": "openai"}
        assert literllm.completion_cost(response) == 0.0
