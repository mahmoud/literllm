import pytest

import literllm
from literllm.providers.gemini import image_usage
from literllm.types import ImageObject, ImageResponse


def _image_generation(wire, model, payload, prompt="Test prompt"):
    wire.reply(json=payload)
    return literllm.image_generation(model=model, prompt=prompt, api_key="test_api_key", api_base=wire.url + "/v1beta")


@pytest.mark.parametrize(
    "model_name",
    ["gemini/gemini-2.5-flash-image", "gemini/gemini-2.0-flash-preview-image-generation", "gemini/gemini-3-pro-image-preview"],
)
def test_gemini_image_generation_usage_metadata(wire, model_name):
    payload = {
        "candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "test_base64_image_data"}}]}}],
        "usageMetadata": {
            "promptTokenCount": 35,
            "candidatesTokenCount": 1716,
            "totalTokenCount": 1751,
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 35}],
            "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 213}, {"modality": "IMAGE", "tokenCount": 1120}],
        },
    }
    response = _image_generation(wire, model_name, payload, "A cute baby sea otter")
    assert len(response.data) > 0
    usage = response.usage
    assert usage is not None
    assert usage.input_tokens == 35
    assert usage.output_tokens == 1716
    assert usage.total_tokens == 1751
    assert usage.input_tokens_details["text_tokens"] == 35
    assert usage.input_tokens_details["image_tokens"] == 0


def test_gemini_image_generation_without_usage_metadata(wire):
    payload = {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "test_base64_image_data"}}]}}]}
    response = _image_generation(wire, "gemini/gemini-3-pro-image-preview", payload)
    assert len(response.data) > 0


def test_gemini_imagen_models_no_usage_extraction(wire):
    response = _image_generation(wire, "gemini/imagen-3.0-generate-001", {"predictions": [{"bytesBase64Encoded": "test_base64_image_data"}]})
    assert response.data is not None
    assert wire.requests[0].path.endswith(":predict")


def test_gemini_image_generation_accumulates_multiple_image_prompt_token_details():
    model = "gemini/gemini-3-pro-image"
    usage = image_usage(
        {
            "promptTokenCount": 200,
            "candidatesTokenCount": 0,
            "totalTokenCount": 200,
            "promptTokensDetails": [
                {"modality": "TEXT", "tokenCount": 10},
                {"modality": "IMAGE", "tokenCount": 90},
                {"modality": "IMAGE", "tokenCount": 100},
            ],
        }
    )
    response = ImageResponse(data=[ImageObject(b64_json="fake_image_data")], usage=usage, model=model)
    observed = literllm.completion_cost(response)
    expected = 200 * literllm.model_cost[model]["input_cost_per_token"]
    assert usage["input_tokens_details"]["image_tokens"] == 190
    assert usage["input_tokens_details"]["text_tokens"] == 10
    assert observed == pytest.approx(expected, rel=1e-12)
