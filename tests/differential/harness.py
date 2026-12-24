"""Run one call through litellm and through literllm against the same wire
reply, and compare what each sent and what each returned."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import litellm

import literllm

# Both libraries always get the same api_base string and key.
BASES = {"openai": "{url}/v1", "anthropic": "{url}", "gemini": "{url}/v1beta", "deepgram": "{url}/v1"}
API_KEY = "test-key"
REPLIES = Path(__file__).parent / "replies"

COMPARED_HEADERS = ("authorization", "x-api-key", "x-goog-api-key", "anthropic-version", "anthropic-beta")


def base(wire, provider: str) -> str:
    return BASES[provider].format(url=wire.url)


def load_reply(name: str):
    """A canned provider reply from ``replies/``: ``<name>.json`` (the
    ``_source`` key stripped) or ``<name>.sse`` (one event payload per
    non-empty line, sent as ``data: <line>``)."""
    path = REPLIES / f"{name}.json"
    if path.exists():
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            data.pop("_source", None)
        return data
    path = REPLIES / f"{name}.sse"
    lines = [ln for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    return lines


@dataclass
class Sent:
    first: object  # tests.wire.Recorded or None
    count: int


def _requests(wire):
    # PostHog batches posted to the same server are not provider requests.
    return [r for r in wire.requests if r.path != "/batch/"]


def run_both(wire, call):
    """``(outcome_litellm, sent_litellm, outcome_literllm, sent_literllm)``.

    An outcome is the return value (a stream is drained into a list of
    chunks) or the raised exception.
    """
    results = []
    for lib in (litellm, literllm):
        wire.clear()
        try:
            out = call(lib)
            out = _drain(out)
        except Exception as e:  # noqa: BLE001 - the exception is the outcome
            out = e
        reqs = _requests(wire)
        results += [out, Sent(reqs[0] if reqs else None, len(reqs))]
    return tuple(results)


def _drain(out):
    if hasattr(out, "__next__") and not isinstance(out, (dict, list)):
        return list(out)
    return out


def _media_type(headers):
    return headers.get("content-type", "").split(";")[0].strip().lower() or None


def _body(rec):
    mt = _media_type(rec.headers)
    if mt == "application/json":
        return rec.json()
    if mt == "multipart/form-data":
        return rec.multipart()
    return rec.body


def same_request(a: Sent, b: Sent):
    assert a.first is not None, "litellm sent no request"
    assert b.first is not None, "literllm sent no request"
    ra, rb = a.first, b.first
    assert ra.method == rb.method
    assert ra.path == rb.path
    assert ra.query == rb.query
    for h in COMPARED_HEADERS:
        if h in ra.headers or h in rb.headers:
            assert ra.headers.get(h) == rb.headers.get(h), h
    assert _media_type(ra.headers) == _media_type(rb.headers)
    assert _body(ra) == _body(rb)


def _g(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    try:
        v = getattr(obj, key)
    except AttributeError:
        return default
    return default if v is None else v


def _dump(obj):
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return dict(obj)


def _cost(obj):
    hidden = getattr(obj, "_hidden_params", None) or {}
    c = hidden.get("response_cost")
    return None if c is None else round(c, 12)


def _usage(u):
    if u is None:
        return None
    ptd = _g(u, "prompt_tokens_details")
    ctd = _g(u, "completion_tokens_details")
    stu = _g(u, "server_tool_use")
    return {
        "prompt_tokens": _g(u, "prompt_tokens"),
        "completion_tokens": _g(u, "completion_tokens"),
        "total_tokens": _g(u, "total_tokens"),
        "cached_tokens": _g(ptd, "cached_tokens"),
        "audio_tokens": _g(ptd, "audio_tokens"),
        "reasoning_tokens": _g(ctd, "reasoning_tokens"),
        "web_search_requests": _g(stu, "web_search_requests"),
    }


def _tool_calls(tcs, ids_from_payload):
    out = []
    for tc in tcs or []:
        fn = _g(tc, "function")
        args = _g(fn, "arguments")
        try:
            args = json.loads(args) if isinstance(args, str) and args else args
        except ValueError:
            pass
        entry = {"name": _g(fn, "name"), "arguments": args}
        tid = _g(tc, "id")
        entry["id"] = tid if ids_from_payload else bool(tid)
        out.append(entry)
    return out


def _thinking(blocks):
    if not blocks:
        return None
    return [dict(b) if not isinstance(b, dict) else b for b in blocks]


def project_chat(resp, ids_from_payload=True):
    choices = []
    for c in _g(resp, "choices", []):
        m = _g(c, "message")
        choices.append(
            {
                "finish_reason": _g(c, "finish_reason"),
                "role": _g(m, "role"),
                "content": _g(m, "content"),
                "reasoning_content": _g(m, "reasoning_content"),
                "thinking_blocks": _thinking(_g(m, "thinking_blocks")),
                "tool_calls": _tool_calls(_g(m, "tool_calls"), ids_from_payload),
            }
        )
    return {
        "choices": choices,
        "model": _g(resp, "model"),
        "usage": _usage(_g(resp, "usage")),
        "response_cost": _cost(resp),
    }


def project_stream(chunks, messages, lib, ids_from_payload=True):
    per_chunk = []
    for ch in chunks:
        for c in _g(ch, "choices", []):
            d = _g(c, "delta")
            frags = []
            for tc in _g(d, "tool_calls") or []:
                fn = _g(tc, "function")
                frags.append(
                    {
                        "index": _g(tc, "index"),
                        "id": (_g(tc, "id") if ids_from_payload else bool(_g(tc, "id"))),
                        "name": _g(fn, "name"),
                        "arguments": _g(fn, "arguments"),
                    }
                )
            entry = (_g(d, "content"), frags, _g(c, "finish_reason"))
            if entry != (None, [], None):
                per_chunk.append(entry)
    built = lib.stream_chunk_builder(chunks, messages=messages)
    return {"chunks": per_chunk, "built": project_chat(built, ids_from_payload) | {"response_cost": None}}


def project_transcription(resp):
    return {"text": _g(resp, "text"), "usage": _dump(_g(resp, "usage")), "response_cost": _cost(resp)}


def project_image(resp):
    data = _g(resp, "data", []) or []
    return {
        "n": len(data),
        "b64": [_g(d, "b64_json") for d in data],
        "usage": _dump(_g(resp, "usage")),
        "response_cost": _cost(resp),
    }


def project_error(exc):
    return {
        "type": type(exc).__name__,
        "status_code": getattr(exc, "status_code", None),
        "llm_provider": getattr(exc, "llm_provider", None),
        "model": getattr(exc, "model", None),
    }


def project(outcome, kind="chat", **kw):
    if isinstance(outcome, BaseException):
        return project_error(outcome)
    return {
        "chat": project_chat,
        "transcription": project_transcription,
        "image": project_image,
    }[kind](outcome, **kw)


def costs_close(a, b):
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-12)


def env_clear():
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "DEEPGRAM_API_KEY"):
        assert var not in os.environ, f"{var} leaked into the test environment"
