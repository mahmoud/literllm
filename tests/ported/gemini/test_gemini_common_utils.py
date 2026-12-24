"""litellm's ``map_openai_image_params_to_gemini`` size mapping, as literllm's ``image_request`` sends it."""

import pytest

from literllm.providers import split_model
from literllm.providers.gemini import image_request


@pytest.mark.parametrize("prefix", ("", "gemini/"))
@pytest.mark.parametrize(
    "model, size, expected",
    (
        ("gemini-3-pro-image", "256x256", {"aspectRatio": "1:1", "imageSize": "1K"}),
        ("gemini-3-pro-image", "512x512", {"aspectRatio": "1:1", "imageSize": "1K"}),
        ("gemini-3-pro-image-preview", "512x512", {"aspectRatio": "1:1", "imageSize": "1K"}),
        ("gemini-3-pro-image", "2048x2048", {"aspectRatio": "1:1", "imageSize": "2K"}),
        ("gemini-3-pro-image", "4096x4096", {"aspectRatio": "1:1", "imageSize": "4K"}),
        ("gemini-3.1-flash-image", "512x512", {"aspectRatio": "1:1", "imageSize": "512"}),
        ("gemini-3.1-flash-image-preview", "512x512", {"aspectRatio": "1:1", "imageSize": "512"}),
        ("gemini-3.1-flash-image", "2048x2048", {"aspectRatio": "1:1", "imageSize": "2K"}),
        ("gemini-3.1-flash-image", "4096x4096", {"aspectRatio": "1:1", "imageSize": "4K"}),
        ("gemini-3.1-flash-lite-image", "256x256", {"aspectRatio": "1:1", "imageSize": "1K"}),
        ("gemini-3.1-flash-lite-image", "512x512", {"aspectRatio": "1:1", "imageSize": "1K"}),
        ("gemini-3.1-flash-lite-image", "2048x2048", {"aspectRatio": "1:1", "imageSize": "1K"}),
        ("gemini-3.1-flash-lite-image", "4096x4096", {"aspectRatio": "1:1", "imageSize": "1K"}),
        ("gemini-2.5-flash-image", "512x512", {"aspectRatio": "1:1"}),
        ("gemini-2.5-flash-image", "1024x256", {"aspectRatio": "21:9"}),
        ("gemini-2.5-flash-image", "256x1024", {"aspectRatio": "9:16"}),
        ("gemini-2.5-flash-image", "8000x1000", {"aspectRatio": "21:9"}),
        ("gemini-2.5-flash-image", "1000x8000", {"aspectRatio": "9:16"}),
        ("gemini-3.1-flash-image", "1024x256", {"aspectRatio": "4:1", "imageSize": "512"}),
    ),
)
def test_size_mapping_respects_model_image_limits(prefix, model, size, expected):
    name = split_model(prefix + model)[1] if prefix else model
    body = image_request(name, "p", {"size": size}, api_key="k", api_base="https://x/v1beta").json
    assert body["generationConfig"]["imageConfig"] == expected
