"""Port of litellm tests/unit/llms/deepgram/audio_transcription/test_deepgram_audio_transcription_transformation.py.

``DeepgramAudioTranscriptionConfig`` methods map onto ``literllm.providers.deepgram``:
``transform_audio_transcription_request`` -> ``stt_request``, ``get_complete_url`` ->
``listen_url``, ``transform_audio_transcription_response`` -> ``stt_response``,
``_reconstruct_diarized_transcript`` -> ``reconstruct_diarized_transcript``.
"""

import io
import traceback

import pytest

from literllm.audio import read_file
from literllm.providers import deepgram
from literllm.types import TranscriptionResponse


@pytest.fixture
def test_bytes():
    return b"litellm", b"litellm"


@pytest.fixture
def test_io_bytes(test_bytes):
    return io.BytesIO(test_bytes[0]), test_bytes[1]


@pytest.fixture
def test_file(tmp_path):
    # Upstream reads tests/gettysburg.wav; any audio bytes on disk exercise the same path.
    path = tmp_path / "gettysburg.wav"
    path.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    f = open(path, "rb")
    content = f.read()
    f.seek(0)
    yield f, content
    f.close()


@pytest.mark.parametrize("fixture_name", ["test_bytes", "test_io_bytes", "test_file"])
def test_audio_file_handling(fixture_name, request):
    (audio_file, expected_output) = request.getfixturevalue(fixture_name)
    result = deepgram.stt_request(
        "deepseek-audio-transcription", read_file(audio_file), {}, api_key="k", api_base=None
    )
    assert result.content == expected_output
    assert result.files is None


def _url(params, api_base=None):
    return deepgram.listen_url(api_base, "nova-2", params)


def test_get_complete_url_basic():
    assert _url({}) == "https://api.deepgram.com/v1/listen?model=nova-2"


def test_get_complete_url_with_punctuate():
    assert _url({"punctuate": True}) == "https://api.deepgram.com/v1/listen?model=nova-2&punctuate=true"


def test_get_complete_url_with_diarize():
    assert _url({"diarize": True}) == "https://api.deepgram.com/v1/listen?model=nova-2&diarize=true"


def test_get_complete_url_with_measurements():
    assert _url({"measurements": True}) == "https://api.deepgram.com/v1/listen?model=nova-2&measurements=true"


def test_get_complete_url_with_multiple_params():
    url = _url({"punctuate": True, "diarize": False, "measurements": True, "smart_format": True})
    assert "model=nova-2" in url
    assert "punctuate=true" in url
    assert "diarize=false" in url
    assert "measurements=true" in url
    assert "smart_format=true" in url
    assert url.startswith("https://api.deepgram.com/v1/listen?")


def test_get_complete_url_with_language_parameter():
    url = _url({"language": "en", "punctuate": True})
    assert url == "https://api.deepgram.com/v1/listen?model=nova-2&punctuate=true"
    assert "language=" not in url


def test_get_complete_url_with_custom_api_base():
    url = _url({"punctuate": True}, api_base="https://custom.deepgram.com/v2")
    assert url == "https://custom.deepgram.com/v2/listen?model=nova-2&punctuate=true"


def test_get_complete_url_with_string_values():
    url = _url({"tier": "enhanced", "version": "latest", "punctuate": True})
    assert "model=nova-2" in url
    assert "tier=enhanced" in url
    assert "version=latest" in url
    assert "punctuate=true" in url
    assert url.startswith("https://api.deepgram.com/v1/listen?")


def test_get_complete_url_with_detect_language():
    assert _url({"detect_language": True}) == "https://api.deepgram.com/v1/listen?model=nova-2&detect_language=true"


def test_get_complete_url_with_detect_language_and_other_params():
    url = _url({"detect_language": True, "punctuate": True, "diarize": False})
    assert "model=nova-2" in url
    assert "detect_language=true" in url
    assert "punctuate=true" in url
    assert "diarize=false" in url
    assert url.startswith("https://api.deepgram.com/v1/listen?")


def _transform(payload):
    return deepgram.stt_response("nova-2", payload)


def test_transform_response_without_diarization():
    words = [("Hello", 0.0, 0.5), ("this", 0.6, 0.8), ("is", 0.9, 1.1), ("a", 1.2, 1.3), ("test", 1.4, 1.8)]
    result = _transform({
        "metadata": {"duration": 10.5},
        "results": {"channels": [{"alternatives": [{
            "transcript": "Hello this is a test.",
            "confidence": 0.99,
            "words": [{"word": w, "start": s, "end": e} for w, s, e in words],
        }]}]},
    })
    assert isinstance(result, TranscriptionResponse)
    assert result.text == "Hello this is a test."
    assert result["task"] == "transcribe"
    assert result["duration"] == 10.5
    assert len(result["words"]) == 5


def test_transform_response_with_diarization_and_paragraphs():
    words = [("Hello", 0.0, 0.5, 0), ("how", 0.6, 0.8, 0), ("are", 0.9, 1.1, 0), ("you", 1.2, 1.3, 0),
             ("I", 2.0, 2.2, 1), ("am", 2.3, 2.5, 1), ("fine", 2.6, 2.9, 1), ("thanks", 3.0, 3.5, 1)]
    result = _transform({
        "metadata": {"duration": 15.0},
        "results": {"channels": [{"alternatives": [{
            "transcript": "Hello how are you I am fine thanks",
            "paragraphs": {"transcript": "\nSpeaker 0: Hello how are you\n\nSpeaker 1: I am fine thanks\n"},
            "words": [{"word": w, "start": s, "end": e, "speaker": k} for w, s, e, k in words],
        }]}]},
    })
    assert isinstance(result, TranscriptionResponse)
    assert result.text == "\nSpeaker 0: Hello how are you\n\nSpeaker 1: I am fine thanks\n"
    assert result["task"] == "transcribe"
    assert result["duration"] == 15.0


def test_transform_response_with_diarization_without_paragraphs():
    words = [("hello", "Hello", 0.0, 0.5, 0), ("how", "how", 0.6, 0.8, 0), ("are", "are", 0.9, 1.1, 0),
             ("you", "you", 1.2, 1.3, 0), ("i", "I", 2.0, 2.2, 1), ("am", "am", 2.3, 2.5, 1),
             ("fine", "fine", 2.6, 2.9, 1), ("thanks", "thanks.", 3.0, 3.5, 1)]
    result = _transform({
        "metadata": {"duration": 15.0},
        "results": {"channels": [{"alternatives": [{
            "transcript": "Hello how are you I am fine thanks",
            "words": [{"word": w, "punctuated_word": p, "start": s, "end": e, "speaker": k} for w, p, s, e, k in words],
        }]}]},
    })
    assert isinstance(result, TranscriptionResponse)
    assert result.text == "Speaker 0: Hello how are you\n\nSpeaker 1: I am fine thanks.\n"
    assert result["task"] == "transcribe"
    assert result["duration"] == 15.0


def test_reconstruct_diarized_transcript_with_punctuated_words():
    result = deepgram.reconstruct_diarized_transcript([
        {"word": "hello", "punctuated_word": "Hello", "speaker": 0},
        {"word": "world", "punctuated_word": "world!", "speaker": 0},
        {"word": "how", "punctuated_word": "How", "speaker": 1},
        {"word": "are", "punctuated_word": "are", "speaker": 1},
        {"word": "you", "punctuated_word": "you?", "speaker": 1},
    ])
    assert "Hello world!" in result
    assert "How are you?" in result
    assert "Speaker 0:" in result
    assert "Speaker 1:" in result


def test_reconstruct_diarized_transcript_fallback_to_word():
    result = deepgram.reconstruct_diarized_transcript([
        {"word": "Hello", "speaker": 0},
        {"word": "world", "speaker": 0},
        {"word": "test", "punctuated_word": "test.", "speaker": 1},
    ])
    assert "Hello world" in result
    assert "test." in result
    assert "Speaker 0:" in result
    assert "Speaker 1:" in result


def test_reconstruct_diarized_transcript_empty_words():
    assert deepgram.reconstruct_diarized_transcript([]) == ""


def test_reconstruct_diarized_transcript_single_speaker():
    result = deepgram.reconstruct_diarized_transcript([
        {"word": "This", "punctuated_word": "This", "speaker": 0},
        {"word": "is", "punctuated_word": "is", "speaker": 0},
        {"word": "a", "punctuated_word": "a", "speaker": 0},
        {"word": "test", "punctuated_word": "test.", "speaker": 0},
    ])
    assert result.count("Speaker 0:") == 1
    assert "This is a test." in result


def test_reconstruct_diarized_transcript_multiple_speaker_changes():
    result = deepgram.reconstruct_diarized_transcript([
        {"word": "Hi", "speaker": 0},
        {"word": "there", "speaker": 0},
        {"word": "Hello", "speaker": 1},
        {"word": "back", "speaker": 0},
        {"word": "Thanks", "speaker": 1},
    ])
    assert result.count("Speaker 0:") == 2
    assert result.count("Speaker 1:") == 2
    assert "Hi there" in result
    assert "Hello" in result
    assert "back" in result
    assert "Thanks" in result


def _deepgram_payload(alternative, channel_fields):
    return {
        "metadata": {"duration": 2.5},
        "results": {"channels": [{"alternatives": [alternative], **channel_fields}]},
    }


@pytest.mark.parametrize(
    ("channel_fields", "expected_language"),
    [
        ({}, "en"),
        ({"detected_language": None}, "en"),
        ({"detected_language": ""}, "en"),
        ({"detected_language": "fr"}, "fr"),
        ({"detected_language": "de", "language_confidence": 0.98}, "de"),
        ({"detected_language": ["es", "en"]}, ["es", "en"]),
    ],
)
def test_transform_response_reports_the_detected_language_or_english(channel_fields, expected_language):
    response = _transform(_deepgram_payload({"transcript": "bonjour"}, channel_fields))
    assert response.text == "bonjour"
    assert response["language"] == expected_language
    assert response["duration"] == 2.5
    assert "words" not in response


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        ([], []),
        ("", []),
        ({}, []),
        (
            [{"word": "hello", "start": 0.0, "end": 0.5, "confidence": 0.9}],
            [{"word": "hello", "start": 0.0, "end": 0.5}],
        ),
        (
            [{"word": None, "start": "0.1", "end": [2]}, {"word": "b", "start": 1, "end": 2}],
            [{"word": None, "start": "0.1", "end": [2]}, {"word": "b", "start": 1, "end": 2}],
        ),
    ],
)
def test_transform_response_maps_words_to_openai_word_timestamps(words, expected):
    payload = _deepgram_payload({"transcript": "hello", "words": words}, {})
    response = _transform(payload)
    assert response["words"] == expected
    assert response._hidden_params == payload


@pytest.mark.parametrize(
    "words",
    [
        "not a list",
        ["not an object"],
        [{"word": "hello", "start": 0.0, "end": 0.5}, None],
        [{"word": "hello", "start": 0.0, "end": 0.5}, ["nested"]],
        [{"word": "hello", "start": 0.0}],
    ],
)
def test_transform_response_keeps_the_transcript_out_of_malformed_words_errors(words):
    payload = _deepgram_payload({"transcript": "hello", "words": words}, {})
    with pytest.raises(ValueError, match="Error transforming Deepgram response: ") as exc_info:
        _transform(payload)
    assert "hello" not in "".join(traceback.format_exception(exc_info.value))


@pytest.mark.parametrize(
    "payload",
    [
        {"results": None},
        _deepgram_payload({"transcript": "hello", "words": 5}, {}),
        {**_deepgram_payload({"transcript": "hello"}, {}), "metadata": None},
        # Upstream's failing lookup here is a pydantic ValidationError; literllm has no pydantic (D4).
        _deepgram_payload({"transcript": ["hello"]}, {}),
    ],
)
def test_transform_response_wraps_the_error_of_the_failing_lookup_without_the_body(payload):
    with pytest.raises(ValueError, match="Error transforming Deepgram response: ") as exc_info:
        _transform(payload)
    failing_lookup = exc_info.value.__context__
    assert isinstance(failing_lookup, TypeError)
    assert str(exc_info.value) == f"Error transforming Deepgram response: {failing_lookup}"
    assert "hello" not in "".join(traceback.format_exception(exc_info.value))
