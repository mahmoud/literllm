"""Ported from litellm 1.113.3 tests/unit/llms/openai/transcriptions/test_openai_transcriptions_handler.py.

Only the response-header tests; the logging object's ``response_headers`` has no
literllm counterpart and is not asserted. Other providers' billing rows: D1.
"""

import asyncio

import literllm

_PROVIDER_HEADERS = {"x-request-id": "req_stt", "x-ratelimit-remaining-requests": "41"}


def _call_kwargs(wire):
    wire.reply(json={"text": "hello"}, headers={"content-type": "application/json", **_PROVIDER_HEADERS})
    return dict(model="openai/gpt-4o-mini-transcribe", file=("audio.wav", b"riff-bytes", "audio/wav"), timeout=10.0,
                api_key="transport-only", api_base=wire.url + "/v1")


def _assert_headers_recorded(response):
    assert response.text == "hello"
    assert response._hidden_params["headers"]["x-request-id"] == "req_stt"
    assert response._hidden_params["additional_headers"]["llm_provider-x-request-id"] == "req_stt"
    assert response._hidden_params["additional_headers"]["x-ratelimit-remaining-requests"] == "41"


def test_audio_transcriptions_records_provider_response_headers(wire):
    _assert_headers_recorded(literllm.transcription(**_call_kwargs(wire)))


def test_async_audio_transcriptions_records_provider_response_headers(wire):
    _assert_headers_recorded(asyncio.run(literllm.atranscription(**_call_kwargs(wire))))
