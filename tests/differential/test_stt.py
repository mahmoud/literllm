"""Transcription corpus S1 to S6."""

from __future__ import annotations

import pytest

from tests.differential.harness import API_KEY, base, load_reply, project, run_both, same_request

AUDIO = b"OggS\x00\x02" + bytes(range(64))


def _set(wire, reply, status=200):
    if isinstance(reply, str):
        wire.reply(status=status, body=reply, headers={"content-type": "text/plain"})
    else:
        wire.reply(status=status, json=reply)


def _compare(wire, call):
    a, sa, b, sb = run_both(wire, call)
    assert sb.count == 1, f"literllm sent {sb.count} requests"
    same_request(sa, sb)
    assert project(a, "transcription") == project(b, "transcription")
    return a, b


def _stt(provider, model, wire, file, **kw):
    def call(lib):
        return lib.transcription(model=model, file=file, api_key=API_KEY, api_base=base(wire, provider), **kw)

    return call


def test_s1_deepgram_params(wire):
    _set(wire, load_reply("deepgram_s1"))
    _compare(
        wire,
        _stt(
            "deepgram",
            "deepgram/nova-2",
            wire,
            ("speech.ogg", AUDIO, "audio/ogg"),
            filler_words=True,
            punctuate=True,
            smart_format=False,
            mip_opt_out=True,
        ),
    )


def test_s2_deepgram_bare_bytes_language(wire):
    _set(wire, load_reply("deepgram_s1"))
    _compare(wire, _stt("deepgram", "deepgram/nova-2", wire, AUDIO, language="en"))


def test_s3_deepgram_speakers(wire):
    _set(wire, load_reply("deepgram_s3"))
    a, b = _compare(wire, _stt("deepgram", "deepgram/nova-2", wire, ("speech.ogg", AUDIO, "audio/ogg"), diarize=True))
    assert b.text == a.text


def test_s4_whisper_params(wire):
    _set(wire, load_reply("openai_s4"))
    _compare(
        wire,
        _stt(
            "openai",
            "openai/whisper-1",
            wire,
            ("speech.ogg", AUDIO, "audio/ogg"),
            language="en",
            prompt="A short greeting.",
            temperature=0.0,
        ),
    )


def test_s5_gpt_4o_transcribe_usage(wire):
    _set(wire, load_reply("openai_s5"))
    _compare(wire, _stt("openai", "openai/gpt-4o-transcribe", wire, ("speech.ogg", AUDIO, "audio/ogg")))


@pytest.mark.parametrize("status", [401, 429, 503])
@pytest.mark.parametrize("provider,model", [("deepgram", "deepgram/nova-2"), ("openai", "openai/whisper-1")])
def test_s6_status(wire, provider, model, status):
    bodies = load_reply(f"{provider}_s6")
    _set(wire, bodies[str(status)], status=status)
    a, sa, b, sb = run_both(wire, _stt(provider, model, wire, ("speech.ogg", AUDIO, "audio/ogg")))
    assert isinstance(a, BaseException) and isinstance(b, BaseException), (a, b)
    assert sb.count == 1
    same_request(sa, sb)
    # DIVERGENCES.md D12: litellm 1.113.3 does not map transcription errors. It
    # raises the raw DeepgramException, or the openai SDK's own exception for
    # OpenAI, with no provider or model. literllm maps the status to litellm's
    # exception class as it does for chat and images.
    assert getattr(a, "llm_provider", None) is None and a.status_code == status
    assert type(a).__module__.split(".")[0] in ("litellm", "openai")
    assert not type(a).__module__.startswith("litellm.exceptions")
    expected = {401: "AuthenticationError", 429: "RateLimitError", 503: "ServiceUnavailableError"}[status]
    assert project(b) == {
        "type": expected,
        "status_code": status,
        "llm_provider": provider,
        "model": model.split("/", 1)[1],
    }
