"""Ported from litellm 1.113.3 tests/unit/llms/openai/image_generation/test_openai_image_generation_extra_headers.py.

litellm checks the ``extra_headers`` the SDK's ``images.generate`` receives;
literllm sends the request itself (D2), so the ports check the recorded request.
"""

import asyncio

import pytest

import literllm

REPLY = {"created": 1700000000, "data": [{"url": "https://example.com/image.png"}]}


def _call(wire, is_async, **kw):
    kwargs = dict(prompt="A white cat", model="openai/dall-e-3", api_key="test-key", api_base=wire.url + "/v1", **kw)
    if is_async:
        return asyncio.run(literllm.aimage_generation(**kwargs))
    return literllm.image_generation(**kwargs)


class TestImageGenerationExtraHeaders:
    def test_sync_image_generation_with_headers(self, wire):
        wire.reply(json=REPLY)
        _call(wire, False, extra_headers={"cf-aig-authorization": "Bearer custom-token"})
        assert wire.requests[0].headers["cf-aig-authorization"] == "Bearer custom-token"

    def test_sync_image_generation_without_headers(self, wire):
        wire.reply(json=REPLY)
        _call(wire, False)
        assert "cf-aig-authorization" not in wire.requests[0].headers
        assert "extra_headers" not in wire.requests[0].json()

    def test_async_image_generation_with_headers(self, wire):
        wire.reply(json=REPLY)
        _call(wire, True, extra_headers={"cf-aig-authorization": "Bearer custom-token"})
        assert wire.requests[0].headers["cf-aig-authorization"] == "Bearer custom-token"

    def test_async_image_generation_without_headers(self, wire):
        wire.reply(json=REPLY)
        _call(wire, True)
        assert "cf-aig-authorization" not in wire.requests[0].headers
        assert "extra_headers" not in wire.requests[0].json()

    @pytest.mark.parametrize("is_async", [False, True])
    def test_caller_headers_never_reach_the_logged_request_body(self, wire, is_async):
        wire.reply(json=REPLY)
        _call(wire, is_async, extra_headers={"cf-aig-authorization": "Bearer custom-token"})
        body = wire.requests[0].json()
        assert "extra_headers" not in body
        assert "cf-aig-authorization" not in str(body)
        assert wire.requests[0].headers["cf-aig-authorization"] == "Bearer custom-token"

    def test_sync_image_generation_forwards_headers_to_async(self, wire):
        wire.reply(json=REPLY)
        _call(wire, True, extra_headers={"x-custom-header": "value"})
        assert wire.requests[0].headers["x-custom-header"] == "value"


class TestImageGenerationEntryPointHeaders:
    def test_extra_headers_reach_openai_provider(self, wire):
        wire.reply(json=REPLY)
        _call(wire, True, extra_headers={"x-custom-header": "value"})
        assert len(wire.requests) == 1
        assert wire.requests[0].headers["x-custom-header"] == "value"
