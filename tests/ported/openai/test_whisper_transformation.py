"""Ported from litellm 1.113.3 tests/unit/llms/openai/transcriptions/test_whisper_transformation.py.

Request shaping runs through ``providers.openai.stt_request``; reply parsing
through ``stt_response`` and, for the content-type checks, over the wire.
"""

import json

import pytest

import literllm
from literllm.providers import openai


class TestWhisperTransformRequestResponseFormat:
    def _transform(self, optional_params: dict) -> dict:
        req = openai.stt_request(
            "whisper-1", ("test.wav", b"fake audio", None), optional_params, api_key="k", api_base="https://x/v1"
        )
        return req.data

    def test_defaults_to_verbose_json_when_unset(self):
        assert self._transform({})["response_format"] == "verbose_json"

    def test_respects_explicit_json(self):
        assert self._transform({"response_format": "json"})["response_format"] == "json"

    def test_respects_explicit_text(self):
        assert self._transform({"response_format": "text"})["response_format"] == "text"

    def test_preserves_verbose_json_when_set(self):
        assert self._transform({"response_format": "verbose_json"})["response_format"] == "verbose_json"


def _transcribe(wire):
    return literllm.transcription(
        model="openai/whisper-1", file=("test.wav", b"fake audio"), api_key="test-key", api_base=wire.url + "/v1"
    )


class TestWhisperTransformResponse:
    def test_parses_json_response(self):
        assert openai.stt_response("whisper-1", {"text": "Hello world"}).text == "Hello world"

    def test_parses_plain_text_response(self, wire):
        wire.reply(body=b"Four score and seven years ago", headers={"content-type": "text/plain"})
        assert _transcribe(wire).text == "Four score and seven years ago"

    def test_malformed_json_body_with_json_content_type_raises(self, wire):
        wire.reply(body=b"<html>502 Bad Gateway</html>", headers={"content-type": "application/json"})
        with pytest.raises(json.JSONDecodeError):
            _transcribe(wire)

    def test_json_content_type_match_is_case_insensitive(self, wire):
        wire.reply(body=b"<html>502 Bad Gateway</html>", headers={"content-type": "Application/JSON; charset=utf-8"})
        with pytest.raises(json.JSONDecodeError):
            _transcribe(wire)

    def test_json_object_without_transcription_fields_keeps_the_body_out_of_the_error(self):
        import traceback

        payload = {"segments": [{"text": "sensitive"}]}
        with pytest.raises(ValueError, match="Invalid response format") as exc_info:
            openai.stt_response("whisper-1", payload)
        assert "sensitive" not in "".join(traceback.format_exception(exc_info.value))
