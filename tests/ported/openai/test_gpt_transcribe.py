"""Ported from litellm 1.113.3 tests/unit/llms/openai/transcriptions/test_gpt_transcribe.py.

Streamed transcription, ``drop_params``, Azure, routers and guardrails are out of
scope (D1, D6); Gemini rows are the reserved ``gemini_transcription`` capability.
"""

import io
import json
import wave

import pytest

import literllm
from literllm.providers import openai


def _one_second_wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\x00\x00" * 16000)
    return buf.getvalue()


def _transcribe(wire, model="openai/whisper-1", **kw):
    return literllm.transcription(
        model=model, file=("sample.wav", _one_second_wav()), api_key="test-key", api_base=wire.url + "/v1", **kw
    )


def test_gpt_transcribe_config_uses_native_parameters_and_json():
    supported = literllm.get_supported_openai_params("gpt-transcribe", request_type="transcription")
    assert supported == ["prompt", "response_format", "keywords", "languages", "stream"]

    request = openai.stt_request(
        "gpt-transcribe",
        ("audio", b"audio", None),
        {"keywords": ["LiteLLM"], "languages": ["en", "fr"], "response_format": "json"},
        api_key="k",
        api_base="https://example.com/v1",
    )
    assert request.data["response_format"] == "json"
    assert request.data["keywords[]"] == ["LiteLLM"]
    assert request.data["languages[]"] == ["en", "fr"]


def test_gpt_transcribe_optional_params_are_preserved(wire):
    wire.reply(json={"text": "hello", "usage": {"type": "duration", "seconds": 1}})
    _transcribe(wire, "openai/gpt-transcribe", keywords=["LiteLLM", "Realtime API"], languages=["en", "fr"])
    fields = wire.requests[0].multipart()
    assert fields["keywords[]"] in ("Realtime API", "LiteLLM")
    body = wire.requests[0].body
    assert body.count(b'name="keywords[]"') == 2
    assert body.count(b'name="languages[]"') == 2
    assert b"Realtime API" in body and b"LiteLLM" in body


def test_transcription_response_preserves_empty_languages():
    from literllm.types import TranscriptionResponse

    response = TranscriptionResponse(text="hello", languages=[])
    assert response.model_dump()["languages"] == []


@pytest.mark.parametrize("model", ["gpt-transcribe"])
def test_gpt_transcribe_rejects_whisper_response_formats(wire, model):
    with pytest.raises(literllm.UnsupportedParamsError, match="only supports response_format 'json' or 'text'"):
        literllm.transcription(
            model=model, file=("sample.wav", b"audio"), response_format="verbose_json", api_key="test-key",
            api_base=wire.url + "/v1",
        )
    assert wire.requests == []


@pytest.mark.parametrize("model", ["gpt-transcribe"])
def test_gpt_transcribe_sends_text_response_format_to_the_provider(wire, model):
    wire.reply(body=b"hello", headers={"content-type": "text/plain"})
    response = literllm.transcription(
        model=model, file=("sample.wav", b"audio"), response_format="text", api_key="test-key",
        api_base=wire.url + "/v1",
    )
    assert response.text == "hello"
    assert len(wire.requests) == 1
    assert b'name="response_format"\r\n\r\ntext\r\n' in wire.requests[0].body


def test_file_transcription_reaches_models_whose_cost_map_lists_other_endpoints(wire):
    wire.reply(json={"text": "hello"})
    whisper_response = _transcribe(wire, "openai/gpt-realtime-whisper")
    assert whisper_response.text == "hello"
    assert [r.path for r in wire.requests] == ["/v1/audio/transcriptions"]


class _LoggedResponseRecorder(literllm.CustomLogger):
    def __init__(self):
        self.responses = []

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.responses.append(kwargs["standard_logging_object"]["response"])


@pytest.fixture
def recorder():
    rec = _LoggedResponseRecorder()
    literllm.callbacks = [rec]
    yield rec
    literllm.callbacks = []


@pytest.mark.parametrize(
    "provider_body",
    ({"text": "hello"}, {"text": "hello", "languages": ["en"]}, {"text": "hello", "languages": None}),
)
def test_transcription_without_parsed_languages_has_no_languages_key(wire, recorder, provider_body):
    wire.reply(json=provider_body)
    response = _transcribe(wire)
    assert response.text == "hello"
    assert "languages" not in response.model_dump()
    logged = recorder.responses[0]
    assert isinstance(logged, dict)
    assert "languages" not in logged


def test_unstreamed_transcription_sends_no_stream_field(wire):
    wire.reply(json={"text": "hello"})
    assert _transcribe(wire).text == "hello"
    assert len(wire.requests) == 1
    assert b'name="stream"' not in wire.requests[0].body


def test_transcription_forwards_both_language_and_languages(wire):
    wire.reply(json={"text": "hello", "usage": {"type": "duration", "seconds": 1}})
    response = _transcribe(wire, "openai/gpt-transcribe", language="en", languages=["fr"])
    assert response.text == "hello"
    assert len(wire.requests) == 1
    assert b'name="language"\r\n\r\nen\r\n' in wire.requests[0].body
    assert b'name="languages[]"\r\n\r\nfr\r\n' in wire.requests[0].body


def test_gpt_transcribe_bills_the_file_length_when_the_provider_reports_zero_seconds(wire):
    wire.reply(json={"text": "hello", "usage": {"type": "duration", "seconds": 0}})
    response = _transcribe(wire, "openai/gpt-transcribe")
    rate = literllm.model_cost["gpt-transcribe"]["input_cost_per_second"]
    assert response._hidden_params["response_cost"] == pytest.approx(rate)
