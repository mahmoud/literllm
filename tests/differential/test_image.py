"""Image corpus I1 to I5."""

from __future__ import annotations

import pytest

from tests.differential.harness import API_KEY, base, load_reply, project, run_both, same_request


def _compare(wire, call):
    a, sa, b, sb = run_both(wire, call)
    assert sb.count == 1, f"literllm sent {sb.count} requests"
    same_request(sa, sb)
    assert project(a, "image") == project(b, "image")
    return a, b


def _img(provider, model, wire, **kw):
    def call(lib):
        return lib.image_generation(
            prompt="A lighthouse at dusk.", model=model, api_key=API_KEY, api_base=base(wire, provider), **kw
        )

    return call


def test_i1_gemini_image_config(wire):
    wire.reply(json=load_reply("gemini_i1"))
    _compare(
        wire,
        _img("gemini", "gemini/gemini-3-pro-image", wire, imageConfig={"aspectRatio": "9:16", "imageSize": "1K"}),
    )


def test_i2_gemini_flash_image(wire):
    wire.reply(json=load_reply("gemini_i2"))
    _compare(wire, _img("gemini", "gemini/gemini-2.5-flash-image", wire))


def test_i3_gemini_empty_image(wire):
    wire.reply(json=load_reply("gemini_i3"))
    a, sa, b, sb = run_both(wire, _img("gemini", "gemini/gemini-2.5-flash-image", wire))
    assert sb.count == 1
    same_request(sa, sb)
    if isinstance(a, BaseException):
        assert project(a) == project(b)
    else:
        assert project(a, "image") == project(b, "image")


def test_i4_openai_gpt_image(wire):
    wire.reply(json=load_reply("openai_i4"))
    _compare(wire, _img("openai", "openai/gpt-image-1", wire, n=1, size="1024x1024", quality="low"))


@pytest.mark.parametrize("status", [400, 429])
@pytest.mark.parametrize(
    "provider,model", [("gemini", "gemini/gemini-2.5-flash-image"), ("openai", "openai/gpt-image-1")]
)
def test_i5_status(wire, provider, model, status):
    bodies = load_reply(f"{provider}_i5")
    wire.reply(status=status, json=bodies[str(status)])
    a, sa, b, sb = run_both(wire, _img(provider, model, wire))
    assert isinstance(a, BaseException) and isinstance(b, BaseException), (a, b)
    assert sb.count == 1
    same_request(sa, sb)
    assert project(a) == project(b)
