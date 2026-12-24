"""Deepgram: pre-recorded transcription on ``/v1/listen``.

Ported from litellm's ``llms/deepgram/audio_transcription/transformation.py``.
The audio bytes are the request body; every caller keyword except the
OpenAI-mapped ``language`` goes into the query string, booleans lowercased.
Deepgram has no chat endpoint in literllm (D1).
"""

from __future__ import annotations

from collections.abc import Mapping

from .. import exceptions
from .._http import Request

API_KEY_ENV = ("DEEPGRAM_API_KEY",)
API_BASE_ENV = ("DEEPGRAM_API_BASE",)
DEFAULT_API_BASE = "https://api.deepgram.com/v1"

OPENAI_PARAMS = ["language"]
# Keywords the entry point handles that never reach the query string.
_NOT_QUERY = {"model", "extra_headers"}


def supported_params(model, request_type="chat_completion"):
    if request_type == "transcription":
        return list(OPENAI_PARAMS)
    return []


def chat_request(model, messages, params, *, api_key, api_base, stream):
    raise exceptions.BadRequestError(
        message="literllm has no chat for deepgram; use transcription", llm_provider="deepgram", model=model
    )


def error_for(status, text, headers, model):
    return None


def _format(value) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def listen_url(api_base, model, params) -> str:
    """``{base}/listen?model=<model>&<provider params>``; ``language`` is
    left out, as litellm leaves it out."""
    from urllib.parse import urlencode

    query = {"model": model}
    for k, v in params.items():
        if v is None or k in _NOT_QUERY or k in OPENAI_PARAMS:
            continue
        query[k] = _format(v)
    base = (api_base or DEFAULT_API_BASE).rstrip("/")
    return f"{base}/listen?{urlencode(query)}"


def stt_request(model, file, params, *, api_key, api_base) -> Request:
    _filename, content, _ctype = file
    headers = {"Authorization": f"Token {api_key}"}
    headers.update(params.get("extra_headers") or {})
    return Request(method="POST", url=listen_url(api_base, model, params), headers=headers, content=content)


def reconstruct_diarized_transcript(words) -> str:
    """Speaker-labelled segments from Deepgram words, as litellm builds them."""
    if not words:
        return ""
    segments = []
    current_speaker = None
    current_words: list = []
    for w in words:
        speaker = w.get("speaker")
        text = w.get("punctuated_word", w.get("word", ""))
        if speaker != current_speaker:
            if current_words:
                segments.append(f"Speaker {current_speaker}: {' '.join(current_words)}")
            current_speaker = speaker
            current_words = [text]
        else:
            current_words.append(text)
    if current_words:
        segments.append(f"\nSpeaker {current_speaker}: {' '.join(current_words)}\n")
    return "\n".join(segments)


def _objects(words) -> list:
    # litellm validates words as an iterable of mappings; messages never echo values.
    if isinstance(words, (str, bytes)) and words:
        raise TypeError("words must be a list of objects")
    out = []
    for w in words:
        if not isinstance(w, Mapping):
            raise TypeError(f"each word must be an object, got {type(w).__name__}")
        out.append(w)
    return out


def _transform(payload):
    from ..types import TranscriptionResponse

    first_channel = payload["results"]["channels"][0]
    alt = first_channel["alternatives"][0]
    diarized = False
    if "words" in alt and len(alt["words"]) > 0:
        diarized = "speaker" in alt["words"][0]
    if not diarized:
        text = alt["transcript"]
    elif "paragraphs" in alt:
        text = alt["paragraphs"]["transcript"]
    else:
        if not isinstance(alt["words"], list):
            raise TypeError("words must be a list")
        text = reconstruct_diarized_transcript(alt["words"])
    if not isinstance(text, str):
        raise TypeError(f"transcript must be a string, got {type(text).__name__}")
    resp = TranscriptionResponse(text=text, usage=None)
    resp.task = "transcribe"
    if not isinstance(first_channel, Mapping):
        raise TypeError("channel must be an object")
    resp.language = first_channel.get("detected_language") or "en"
    resp.duration = duration = payload["metadata"]["duration"]
    # litellm's report_duration_usage_when_provider_sent_none
    if isinstance(duration, (int, float)) and duration > 0:
        resp.usage = {"type": "duration", "seconds": duration}
    if "words" in alt:
        resp.words = [{"word": w["word"], "start": w["start"], "end": w["end"]} for w in _objects(alt["words"])]
    if not isinstance(payload, dict):
        raise TypeError("body must be an object")
    resp._hidden_params = dict(payload)
    return resp


def stt_response(model, payload, *, file=None, params=None):
    """A ``TranscriptionResponse`` from Deepgram's JSON body. Any malformed
    body raises ``ValueError("Error transforming Deepgram response: ...")``
    whose text never carries the transcript."""
    try:
        return _transform(payload)
    except Exception as e:  # noqa: BLE001 - litellm wraps every lookup failure
        raise ValueError(f"Error transforming Deepgram response: {e}") from None
