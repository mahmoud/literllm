"""Port of litellm tests/unit/llms/deepgram/test_deepgram_mock_transcription.py.

Upstream patches litellm's HTTP handler; these run against the ``wire`` fixture.
"""

import io
from urllib.parse import parse_qs, urlsplit

import pytest

import literllm


@pytest.fixture
def mock_deepgram_response():
    words = [
        ("Hello", 0.0, 0.5, 0.99),
        ("this", 0.6, 0.8, 0.98),
        ("is", 0.9, 1.1, 0.97),
        ("a", 1.2, 1.3, 0.96),
        ("test", 1.4, 1.8, 0.95),
        ("transcription", 1.9, 2.8, 0.94),
    ]
    return {
        "metadata": {
            "transaction_key": "deprecated",
            "request_id": "test-request-id",
            "sha256": "test-sha",
            "created": "2024-01-01T00:00:00.000Z",
            "duration": 10.5,
            "channels": 1,
            "models": ["nova-2"],
        },
        "results": {
            "channels": [
                {
                    "alternatives": [
                        {
                            "transcript": "Hello, this is a test transcription.",
                            "confidence": 0.99,
                            "words": [{"word": w, "start": s, "end": e, "confidence": c} for w, s, e, c in words],
                        }
                    ]
                }
            ]
        },
    }


@pytest.fixture
def test_audio_bytes():
    return b"fake_audio_data_for_testing"


@pytest.fixture
def test_audio_file():
    return io.BytesIO(b"fake_audio_data_for_testing")


def _metadata(duration):
    return {
        "transaction_key": "deprecated",
        "request_id": "test-request-id",
        "sha256": "test-sha",
        "created": "2024-01-01T00:00:00.000Z",
        "duration": duration,
        "channels": 1,
        "models": ["nova-2"],
    }


def _query(url):
    return parse_qs(urlsplit(url).query)


class TestDeepgramMockTranscription:
    @pytest.mark.parametrize(
        "optional_params,expected_url",
        [
            ({}, "https://api.deepgram.com/v1/listen?model=nova-2"),
            ({"punctuate": True}, "https://api.deepgram.com/v1/listen?model=nova-2&punctuate=true"),
            ({"diarize": True}, "https://api.deepgram.com/v1/listen?model=nova-2&diarize=true"),
            ({"measurements": True}, "https://api.deepgram.com/v1/listen?model=nova-2&measurements=true"),
            ({"diarize": False}, "https://api.deepgram.com/v1/listen?model=nova-2&diarize=false"),
            ({"tier": "enhanced"}, "https://api.deepgram.com/v1/listen?model=nova-2&tier=enhanced"),
            ({"version": "latest"}, "https://api.deepgram.com/v1/listen?model=nova-2&version=latest"),
            ({"language": "en", "punctuate": True}, "https://api.deepgram.com/v1/listen?model=nova-2&punctuate=true"),
            (
                {"punctuate": True, "diarize": False},
                "https://api.deepgram.com/v1/listen?model=nova-2&punctuate=true&diarize=false",
            ),
            (
                {"punctuate": True, "diarize": False, "measurements": True, "smart_format": True, "tier": "enhanced"},
                None,
            ),
        ],
    )
    def test_transcription_url_generation(self, wire, mock_deepgram_response, test_audio_bytes, optional_params, expected_url):
        wire.reply(json=mock_deepgram_response)
        response = literllm.transcription(
            model="deepgram/nova-2", file=test_audio_bytes, api_key="test-api-key", api_base=wire.url + "/v1", **optional_params
        )
        assert len(wire.requests) == 1
        req = wire.requests[0]
        assert req.path == "/v1/listen"
        if expected_url is None:
            assert req.query == {
                "model": ["nova-2"],
                "punctuate": ["true"],
                "diarize": ["false"],
                "measurements": ["true"],
                "smart_format": ["true"],
                "tier": ["enhanced"],
            }
        else:
            assert req.query == _query(expected_url)
        assert req.headers["authorization"] == "Token test-api-key"
        assert req.body == test_audio_bytes
        assert response.text == "Hello, this is a test transcription."
        assert hasattr(response, "_hidden_params")

    def test_transcription_with_custom_api_base(self, wire, mock_deepgram_response, test_audio_bytes):
        wire.reply(json=mock_deepgram_response)
        response = literllm.transcription(
            model="deepgram/nova-2", file=test_audio_bytes, api_key="test-api-key", api_base=wire.url + "/v2", punctuate=True
        )
        req = wire.requests[0]
        assert req.path == "/v2/listen"
        assert req.query == {"model": ["nova-2"], "punctuate": ["true"]}
        assert response.text == "Hello, this is a test transcription."

    def test_transcription_with_file_object(self, wire, mock_deepgram_response, test_audio_file):
        wire.reply(json=mock_deepgram_response)
        response = literllm.transcription(
            model="deepgram/nova-2", file=test_audio_file, api_key="test-api-key", api_base=wire.url + "/v1", punctuate=True
        )
        req = wire.requests[0]
        assert req.path == "/v1/listen"
        assert req.query == {"model": ["nova-2"], "punctuate": ["true"]}
        assert req.body == b"fake_audio_data_for_testing"
        assert response.text == "Hello, this is a test transcription."

    def test_transcription_response_with_detected_language(self, wire, test_audio_bytes):
        words = [{"word": "Bonjour", "start": 0.0, "end": 0.5, "confidence": 0.99},
                 {"word": "le", "start": 0.5, "end": 0.7, "confidence": 0.98},
                 {"word": "monde", "start": 0.7, "end": 1.2, "confidence": 0.97}]
        wire.reply(json={
            "metadata": _metadata(1.2),
            "results": {"channels": [{"detected_language": "fr", "alternatives": [
                {"transcript": "Bonjour le monde", "confidence": 0.99, "words": words}]}]},
        })
        response = literllm.transcription(
            model="deepgram/nova-2", file=test_audio_bytes, api_key="test-api-key", api_base=wire.url + "/v1", detect_language=True
        )
        assert response["language"] == "fr"
        assert response.text == "Bonjour le monde"
        assert response["task"] == "transcribe"
        assert response["duration"] == 1.2
        assert len(response["words"]) == 3

    def test_transcription_response_without_detected_language(self, wire, test_audio_bytes):
        wire.reply(json={
            "metadata": _metadata(0.8),
            "results": {"channels": [{"alternatives": [{"transcript": "Hello world", "confidence": 0.99}]}]},
        })
        response = literllm.transcription(
            model="deepgram/nova-2", file=test_audio_bytes, api_key="test-api-key", api_base=wire.url + "/v1"
        )
        assert response["language"] == "en"
        assert response.text == "Hello world"
        assert response["task"] == "transcribe"
        assert response["duration"] == 0.8

    def test_transcription_response_with_empty_detected_language(self, wire, test_audio_bytes):
        wire.reply(json={
            "metadata": _metadata(1.0),
            "results": {"channels": [{"detected_language": None, "alternatives": [
                {"transcript": "Test transcript", "confidence": 0.99}]}]},
        })
        response = literllm.transcription(
            model="deepgram/nova-2", file=test_audio_bytes, api_key="test-api-key", api_base=wire.url + "/v1", detect_language=True
        )
        assert response["language"] == "en"
        assert response.text == "Test transcript"
        assert response["task"] == "transcribe"
        assert response["duration"] == 1.0
