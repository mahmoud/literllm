"""Chat corpus C1 to C20: every case through litellm and literllm, same wire reply.

For each case ``same_request`` holds and the two projections are equal,
except where a case names a DIVERGENCES.md entry and asserts each side's
own outcome. Canned replies live in ``replies/<provider>_<case>.json|.sse``.
"""

from __future__ import annotations

import asyncio
import base64
import socket
from typing import Literal

import pydantic
import pytest

from tests.differential.harness import (
    API_KEY,
    base,
    load_reply,
    project,
    project_stream,
    run_both,
    same_request,
)

MODELS = {
    "openai": "openai/gpt-4o-mini",
    "anthropic": "anthropic/claude-haiku-4-5",
    "gemini": "gemini/gemini-2.5-flash",
}
PROVIDERS = list(MODELS)
# Gemini replies carry no tool call ids; both libraries generate one.
IDS_FROM_PAYLOAD = {"openai": True, "anthropic": True, "gemini": False}

MESSAGES = [
    {"role": "system", "content": "You are terse."},
    {"role": "user", "content": "Say hi."},
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Current time in a timezone.",
            "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]},
        },
    },
]

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "person",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "address": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                    "required": ["city", "zip"],
                    "additionalProperties": False,
                },
                "tags": {"type": "array", "items": {"type": "string"}},
                "role": {"type": "string", "enum": ["admin", "member"]},
            },
            "required": ["name", "address", "tags", "role"],
            "additionalProperties": False,
        },
    },
}

# A 1x1 transparent PNG.
PNG = base64.b64encode(
    bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
        "1f15c4890000000d49444154789c6360000002000001e221bc330000000049454e44ae426082"
    )
).decode()
OGG = base64.b64encode(b"OggS\x00\x02" + b"\x00" * 20).decode()
PDF = base64.b64encode(b"%PDF-1.4\n%test\n").decode()

TOOL_ROUND_TRIP = [
    {"role": "user", "content": "Weather in Paris?"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_abc123",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_abc123", "content": '{"temp_c": 18}'},
]


def _set_reply(wire, reply, status=200):
    if isinstance(reply, list):
        wire.reply(status=status, sse=reply)
    else:
        wire.reply(status=status, json=reply)


def _compare(wire, provider, call, *, kind="chat", stream_messages=None):
    a, sa, b, sb = run_both(wire, call)
    assert sb.count == 1, f"literllm sent {sb.count} requests"
    same_request(sa, sb)
    ids = IDS_FROM_PAYLOAD[provider]
    if stream_messages is not None:
        import litellm

        import literllm

        assert not isinstance(a, BaseException), a
        assert not isinstance(b, BaseException), b
        assert project_stream(a, stream_messages, litellm, ids) == project_stream(b, stream_messages, literllm, ids)
    else:
        kw = {"ids_from_payload": ids} if kind == "chat" and not isinstance(a, BaseException) else {}
        pa = project(a, kind, **kw)
        pb = project(b, kind, **({"ids_from_payload": ids} if kind == "chat" and not isinstance(b, BaseException) else {}))
        assert pa == pb
    return a, b


def _completion(provider, model=None, messages=MESSAGES, wire=None, **kw):
    def call(lib):
        return lib.completion(
            model=model or MODELS[provider],
            messages=messages,
            api_key=API_KEY,
            api_base=base(wire, provider),
            **kw,
        )

    return call


@pytest.mark.parametrize("provider", PROVIDERS)
def test_c1_text(wire, provider):
    _set_reply(wire, load_reply(f"{provider}_c1"))
    _compare(wire, provider, _completion(provider, wire=wire, max_tokens=256, temperature=0.2))


@pytest.mark.parametrize("provider", PROVIDERS)
def test_c2_json_schema(wire, provider):
    _set_reply(wire, load_reply(f"{provider}_c2"))
    _compare(wire, provider, _completion(provider, wire=wire, response_format=RESPONSE_FORMAT))


@pytest.mark.parametrize("provider", PROVIDERS)
def test_c3_tools(wire, provider):
    _set_reply(wire, load_reply(f"{provider}_c3"))
    _compare(wire, provider, _completion(provider, wire=wire, tools=TOOLS, tool_choice="auto"))


@pytest.mark.parametrize("provider", PROVIDERS)
def test_c4_tool_round_trip(wire, provider):
    _set_reply(wire, load_reply(f"{provider}_c1"))
    _compare(wire, provider, _completion(provider, wire=wire, messages=TOOL_ROUND_TRIP, tools=TOOLS))


@pytest.mark.parametrize("provider", PROVIDERS)
def test_c5_image_url(wire, provider):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}},
            ],
        }
    ]
    _set_reply(wire, load_reply(f"{provider}_c1"))
    _compare(wire, provider, _completion(provider, wire=wire, messages=messages))


def _file_messages(provider):
    data = f"data:audio/ogg;base64,{OGG}" if provider == "gemini" else f"data:application/pdf;base64,{PDF}"
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Summarize this file."},
                {"type": "file", "file": {"file_data": data}},
            ],
        }
    ]


@pytest.mark.parametrize("provider", PROVIDERS)
def test_c6_file_part(wire, provider):
    _set_reply(wire, load_reply(f"{provider}_c1"))
    _compare(wire, provider, _completion(provider, wire=wire, messages=_file_messages(provider)))


REASONING_MODELS = {
    "openai": "openai/gpt-5-mini",
    "anthropic": "anthropic/claude-sonnet-4-6",
    "gemini": "gemini/gemini-2.5-flash",
}


@pytest.mark.parametrize("effort", ["none", "minimal", "low", "medium", "high"])
@pytest.mark.parametrize("provider", PROVIDERS)
def test_c7_reasoning_effort(wire, provider, effort):
    _set_reply(wire, load_reply(f"{provider}_c7"))
    call = _completion(provider, model=REASONING_MODELS[provider], wire=wire, reasoning_effort=effort)
    a, sa, b, sb = run_both(wire, call)
    if isinstance(a, BaseException):
        # Where litellm raises, literllm raises the same class (and sends nothing more than litellm).
        assert type(b).__name__ == type(a).__name__, (a, b)
        assert sb.count == sa.count
        return
    assert sb.count == 1
    same_request(sa, sb)
    ids = IDS_FROM_PAYLOAD[provider]
    assert project(a, ids_from_payload=ids) == project(b, ids_from_payload=ids)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_c8_stream_text(wire, provider):
    _set_reply(wire, load_reply(f"{provider}_c8"))
    _compare(
        wire,
        provider,
        _completion(provider, wire=wire, stream=True, stream_options={"include_usage": True}),
        stream_messages=MESSAGES,
    )


@pytest.mark.parametrize("provider", PROVIDERS)
def test_c9_stream_tool_call(wire, provider):
    _set_reply(wire, load_reply(f"{provider}_c9"))
    _compare(
        wire,
        provider,
        _completion(provider, wire=wire, tools=TOOLS, stream=True, stream_options={"include_usage": True}),
        stream_messages=MESSAGES,
    )


@pytest.mark.parametrize("provider", PROVIDERS)
def test_c10_length(wire, provider):
    _set_reply(wire, load_reply(f"{provider}_c10"))
    a, b = _compare(wire, provider, _completion(provider, wire=wire, max_tokens=5))
    assert a.choices[0].finish_reason == b.choices[0].finish_reason == "length"


@pytest.mark.parametrize("provider", PROVIDERS)
def test_c11_cached_and_reasoning_usage(wire, provider):
    _set_reply(wire, load_reply(f"{provider}_c11"))
    messages = _file_messages("gemini") if provider == "gemini" else MESSAGES
    _compare(wire, provider, _completion(provider, wire=wire, messages=messages))


@pytest.mark.parametrize("status", [400, 401, 403, 404, 408, 429, 500, 503])
@pytest.mark.parametrize("provider", PROVIDERS)
def test_c12_status(wire, provider, status):
    bodies = load_reply(f"{provider}_c12")
    _set_reply(wire, bodies[str(status)], status=status)
    a, sa, b, sb = run_both(wire, _completion(provider, wire=wire))
    assert isinstance(a, BaseException) and isinstance(b, BaseException), (a, b)
    assert sb.count == 1
    same_request(sa, sb)
    assert project(a) == project(b)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_c13_timeout_and_connection(wire, provider):
    wire.reply(json=load_reply(f"{provider}_c1"), delay_s=1.0)
    a, _, b, sb = run_both(wire, _completion(provider, wire=wire, timeout=0.2))
    assert type(a).__name__ == type(b).__name__ == "Timeout", (a, b)
    assert sb.count == 1
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    def closed(lib):
        return lib.completion(
            model=MODELS[provider],
            messages=MESSAGES,
            api_key=API_KEY,
            api_base=base(wire, provider).replace(wire.url, f"http://127.0.0.1:{port}"),
        )

    a, _, b, _ = run_both(wire, closed)
    assert type(b).__name__ == "APIConnectionError", b
    # DIVERGENCES.md D13: litellm raises InternalServerError for a refused
    # connection on OpenAI and Anthropic; literllm raises APIConnectionError.
    assert type(a).__name__ == (
        "InternalServerError" if provider in ("openai", "anthropic") else "APIConnectionError"
    ), a


def test_c14_anthropic_web_search(wire):
    _set_reply(wire, load_reply("anthropic_c14"))
    a, b = _compare(
        wire, "anthropic", _completion("anthropic", wire=wire, web_search_options={"search_context_size": "medium"})
    )
    assert b.usage.server_tool_use.web_search_requests >= 1


def test_c15_gemini_service_tier(wire):
    _set_reply(wire, load_reply("gemini_c1"))
    _compare(wire, "gemini", _completion("gemini", wire=wire, service_tier="priority"))


def test_c16_gemini_sampling_params_unsupported(wire):
    _set_reply(wire, load_reply("gemini_c1"))
    a, sa, b, sb = run_both(
        wire, _completion("gemini", model="gemini/gemini-3.8-flash", wire=wire, temperature=0.2)
    )
    assert project(a) == project(b)
    assert sa.count == sb.count


@pytest.mark.parametrize("provider", ["anthropic", "gemini"])
def test_c17_thinking_round_trip(wire, provider):
    """Anthropic: thinking blocks in the reply, sent back in a tool round trip.
    Gemini: the thought signature carried in the tool call id and sent back."""
    _set_reply(wire, load_reply(f"{provider}_c17"))
    a, b = _compare(wire, provider, _completion(provider, wire=wire, tools=TOOLS))
    # Send each side's own reply back in a round trip: same request again.
    follow = load_reply(f"{provider}_c1")
    _set_reply(wire, follow)

    def round_trip(lib):
        prior = a if lib.__name__ == "litellm" else b
        msg = prior.choices[0].message
        tc = msg.tool_calls[0]
        assistant = {
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            ],
        }
        if msg.get("thinking_blocks"):
            assistant["thinking_blocks"] = [dict(t) if not isinstance(t, dict) else t for t in msg.thinking_blocks]
        messages = [
            {"role": "user", "content": "Weather in Paris?"},
            assistant,
            {"role": "tool", "tool_call_id": tc.id, "content": '{"temp_c": 18}'},
        ]
        return lib.completion(
            model=MODELS[provider], messages=messages, tools=TOOLS, api_key=API_KEY, api_base=base(wire, provider)
        )

    if provider == "gemini":
        # Generated tool call ids differ between the libraries, so compare the
        # request bodies, where the signature must come back identically.
        ra, sa, rb, sb = run_both(wire, round_trip)
        assert sb.count == 1
        same_request(sa, sb)
        assert project(ra, ids_from_payload=False) == project(rb, ids_from_payload=False)
    else:
        _compare(wire, provider, round_trip)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_c18_async(wire, provider):
    def acall(**kw):
        def call(lib):
            async def go():
                out = await lib.acompletion(
                    model=MODELS[provider], messages=MESSAGES, api_key=API_KEY, api_base=base(wire, provider), **kw
                )
                if kw.get("stream"):
                    return [c async for c in out]
                return out

            return asyncio.run(go())

        return call

    _set_reply(wire, load_reply(f"{provider}_c1"))
    _compare(wire, provider, acall(max_tokens=256, temperature=0.2))
    _set_reply(wire, load_reply(f"{provider}_c3"))
    _compare(wire, provider, acall(tools=TOOLS, tool_choice="auto"))
    _set_reply(wire, load_reply(f"{provider}_c8"))
    _compare(wire, provider, acall(stream=True, stream_options={"include_usage": True}), stream_messages=MESSAGES)


UNMAPPED = {
    "openai": "openai/gpt-literllm-unmapped",
    "anthropic": "anthropic/claude-literllm-unmapped",
    "gemini": "gemini/gemini-literllm-unmapped",
}


@pytest.mark.parametrize("provider", PROVIDERS)
def test_c19_unmapped_model(wire, provider):
    _set_reply(wire, load_reply(f"{provider}_c1"))
    a, sa, b, sb = run_both(wire, _completion(provider, model=UNMAPPED[provider], wire=wire))
    # Both send the unmapped model to the provider, identically.
    assert not isinstance(a, BaseException), a
    assert not isinstance(b, BaseException), b
    assert sb.count == 1
    same_request(sa, sb)
    # DIVERGENCES.md D9: litellm prices the call from the reply's model field;
    # literllm prices the model that was asked for, and reports None for an
    # unmapped one. A Gemini reply without modelVersion gives litellm no
    # model to fall back to, so it reports None too.
    if provider == "gemini":
        assert a._hidden_params["response_cost"] is None
    else:
        assert a._hidden_params["response_cost"] is not None
    assert b._hidden_params["response_cost"] is None
    assert project(a) | {"response_cost": None} == project(b)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_c20_missing_key(wire, provider):
    _set_reply(wire, load_reply(f"{provider}_c1"))

    def call(lib):
        return lib.completion(model=MODELS[provider], messages=MESSAGES, api_base=base(wire, provider))

    a, sa, b, sb = run_both(wire, call)
    # Neither library sends a request without a key.
    assert sa.count == sb.count == 0
    # DIVERGENCES.md D10: literllm always raises AuthenticationError (401);
    # litellm raises InternalServerError for OpenAI and APIConnectionError
    # for Gemini, AuthenticationError for Anthropic.
    assert type(a).__name__ == {
        "openai": "InternalServerError",
        "anthropic": "AuthenticationError",
        "gemini": "APIConnectionError",
    }[provider]
    assert type(b).__name__ == "AuthenticationError"
    assert b.status_code == 401
    assert b.llm_provider == provider


class _Address(pydantic.BaseModel):
    city: str
    zip: str


class _Person(pydantic.BaseModel):
    name: str
    address: _Address
    tags: list[str]
    role: Literal["admin", "member"]
    nickname: str | None = None


@pytest.mark.parametrize("provider", PROVIDERS)
def test_c21_pydantic_response_format(wire, provider):
    # A pydantic model class as response_format (what dspy's JSONAdapter passes):
    # OpenAI gets the strict schema, Anthropic the class schema under /$defs/ refs,
    # Gemini the class schema with $ref kept.
    _set_reply(wire, load_reply(f"{provider}_c2"))
    _compare(wire, provider, _completion(provider, wire=wire, response_format=_Person))


@pytest.mark.parametrize("provider", PROVIDERS)
def test_c22_usage_iterates_like_pydantic(wire, provider):
    # dict(usage) keeps nested details as objects, as pydantic's __iter__ does:
    # dspy's history entry is dict(response.usage), and callers read
    # entry["usage"]["completion_tokens_details"].reasoning_tokens.
    _set_reply(wire, load_reply(f"{provider}_c11"))
    messages = _file_messages("gemini") if provider == "gemini" else MESSAGES
    a, _, b, _ = run_both(wire, _completion(provider, wire=wire, messages=messages))

    def shape(resp):
        usage = dict(resp.usage)
        return (
            getattr(usage.get("completion_tokens_details"), "reasoning_tokens", "dict"),
            getattr(usage.get("prompt_tokens_details"), "cached_tokens", "dict"),
        )

    assert shape(a) == shape(b)
