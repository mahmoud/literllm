"""Ported from litellm 1.113.3 tests/unit/llms/openai/test_openai_common_utils.py.

Azure rows are dropped (D1). The output-limit tests pin litellm's mapping of
OpenAI's "max_tokens or model output limit was reached" 400 to a
length-truncated reply.
"""

import asyncio

import pytest

import literllm
from literllm.providers import openai

OUTPUT_LIMIT_400_MESSAGE = (
    "Could not finish the message because max_tokens or model output limit was reached. "
    "Please try again with higher max_tokens."
)
GENUINE_400_MESSAGE = "Invalid value for 'max_tokens': integer above maximum value. Expected <= 128000, got 999999999."


def _kwargs(wire, message, **overrides):
    wire.reply(status=400, json={"error": {"message": message, "type": "invalid_request_error"}})
    return {"model": "openai/gpt-5.6-sol", "api_key": "sk-not-a-real-key", "api_base": wire.url + "/v1",
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, **overrides}


@pytest.mark.parametrize("provider", ["openai"])
def test_sync_output_limit_400_maps_to_length_truncated_response(wire, provider):
    response = literllm.completion(**_kwargs(wire, OUTPUT_LIMIT_400_MESSAGE))
    assert response.choices[0].finish_reason == "length"
    assert response.choices[0].message.content == ""
    assert response.usage.completion_tokens == 0


@pytest.mark.parametrize("provider", ["openai"])
def test_async_output_limit_400_maps_to_length_truncated_response(wire, provider):
    response = asyncio.run(literllm.acompletion(**_kwargs(wire, OUTPUT_LIMIT_400_MESSAGE)))
    assert response.choices[0].finish_reason == "length"
    assert response.choices[0].message.content == ""
    assert response.usage.completion_tokens == 0


@pytest.mark.parametrize("provider", ["openai"])
def test_sync_streaming_output_limit_400_maps_to_length_truncated_stream(wire, provider):
    chunks = list(literllm.completion(**_kwargs(wire, OUTPUT_LIMIT_400_MESSAGE, stream=True)))
    assert [c.choices[0].finish_reason for c in chunks].count("length") == 1
    assert all(not c.choices[0].delta.content for c in chunks)


@pytest.mark.parametrize("provider", ["openai"])
def test_async_streaming_output_limit_400_maps_to_length_truncated_stream(wire, provider):
    async def run():
        stream = await literllm.acompletion(**_kwargs(wire, OUTPUT_LIMIT_400_MESSAGE, stream=True))
        return [c async for c in stream]

    chunks = asyncio.run(run())
    assert [c.choices[0].finish_reason for c in chunks].count("length") == 1
    assert all(not c.choices[0].delta.content for c in chunks)


@pytest.mark.parametrize("provider", ["openai"])
@pytest.mark.parametrize("stream", [False, True])
def test_sync_genuine_bad_request_still_raises(wire, provider, stream):
    with pytest.raises(literllm.BadRequestError):
        list(literllm.completion(**_kwargs(wire, GENUINE_400_MESSAGE, stream=stream)))


@pytest.mark.parametrize("provider", ["openai"])
@pytest.mark.parametrize("stream", [False, True])
def test_async_genuine_bad_request_still_raises(wire, provider, stream):
    async def run():
        result = await literllm.acompletion(**_kwargs(wire, GENUINE_400_MESSAGE, stream=stream))
        if stream:
            async for _ in result:
                pass

    with pytest.raises(literllm.BadRequestError):
        asyncio.run(run())


@pytest.mark.parametrize(
    ("api_base", "expected"),
    [
        ("https://api.openai.com/v1", True),
        ("https://api.openai.com:443/v1/", True),
        ("https://southcentralus.privatelink.api.openai.com/v1", True),
        ("https://eu.api.openai.com/v1", True),
        ("HTTPS://API.OPENAI.COM/v1", True),
        ("https://my-gateway.example/v1", False),
        ("https://api.openai.com.evil.example/v1", False),
        ("https://notapi.openai.com/v1", False),
        ("https://gateway.example/v1?upstream=api.openai.com", False),
        ("not a url", False),
    ],
)
def test_is_openai_backed_api_base_decides_by_hostname_only(api_base, expected):
    assert openai._is_openai_backed(api_base) is expected


@pytest.mark.parametrize("upstream_body", ["upstream is down", "<html>bad gateway</html>", "[1, 2]", "12345"])
def test_an_error_body_that_is_not_a_json_object_keeps_the_upstream_status(wire, upstream_body):
    wire.reply(status=400, body=upstream_body.encode())
    with pytest.raises(literllm.BadRequestError) as raised:
        literllm.completion(model="openai/test-model", api_base=wire.url + "/v1", api_key="test-key",
                            messages=[{"role": "user", "content": "hi"}])
    assert raised.value.status_code == 400
    assert upstream_body in raised.value.message
