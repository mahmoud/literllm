"""Ported from litellm 1.113.3 tests/unit/llms/openai/image_generation/test_gpt_transformation.py.

The Azure config row is dropped (D1).
"""

from literllm.providers import openai


def test_transform_image_generation_response_keeps_provider_echo():
    image_response = openai.image_response(
        "gpt-image-2",
        {
            "created": 1788457009,
            "data": [{"b64_json": "/9j/4AAQSkZJRg=="}],
            "output_format": "jpeg",
            "background": "opaque",
            "quality": "low",
            "size": "1024x1024",
        },
        params={"output_format": "jpeg"},
    )

    assert image_response.output_format == "jpeg"
    assert image_response.quality == "low"
    assert image_response.background == "opaque"
