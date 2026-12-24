"""Media URLs (DIVERGENCES.md D16).

Where litellm downloads a URL and inlines the bytes, literllm refuses before
sending anything. litellm's fetch of a local URL is refused by its own host
check, so neither side reaches the provider here; the litellm error shows it
tried. Where litellm passes a URL through, both send the same request.
"""

from __future__ import annotations

import pytest

from tests.differential.harness import API_KEY, base, load_reply, run_both, same_request
from tests.differential.test_chat import MODELS


def _image(url):
    return [{"role": "user", "content": [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": url}}]}]


def _file_id(url):
    return [{"role": "user", "content": [{"type": "text", "text": "Summarize."}, {"type": "file", "file": {"file_id": url}}]}]


def _call(provider, wire, messages):
    def call(lib):
        return lib.completion(model=MODELS[provider], messages=messages, api_key=API_KEY, api_base=base(wire, provider))

    return call


@pytest.mark.parametrize(
    "provider,messages",
    [
        ("anthropic", lambda url: _image(url + "/media/cat.png")),
        ("gemini", lambda url: _image(url + "/media/cat.png")),
        ("gemini", lambda url: _image(url.replace("http://", "https://") + "/media/cat.png")),
        ("openai", lambda url: _file_id(url + "/media/doc.pdf")),
    ],
    ids=["anthropic-http-image", "gemini-http-image", "gemini-https-image", "openai-file-id-url"],
)
def test_url_litellm_downloads_is_refused(wire, provider, messages):
    wire.reply(json=load_reply(f"{provider}_c1"))
    a, sa, b, sb = run_both(wire, _call(provider, wire, messages(wire.url)))
    assert type(b).__name__ == "BadRequestError", b
    assert "does not download" in str(b)
    assert sb.count == 0
    # litellm tries to fetch the URL itself (and refuses a local host); it never reaches the provider.
    assert isinstance(a, Exception) and "fetch" in str(a).lower(), a
    assert sa.count == 0


@pytest.mark.parametrize(
    "provider,url",
    [
        ("anthropic", "https://example.com/cat.png"),
        ("openai", "https://example.com/cat.png"),
        # A Gemini Files API URI: Google fetches it, so litellm passes it through.
        ("gemini", "https://generativelanguage.googleapis.com/v1beta/files/abc123"),
    ],
)
def test_url_the_provider_fetches_passes_through(wire, provider, url):
    wire.reply(json=load_reply(f"{provider}_c1"))
    a, sa, b, sb = run_both(wire, _call(provider, wire, _image(url)))
    assert not isinstance(b, BaseException), b
    assert sb.count == 1
    same_request(sa, sb)
