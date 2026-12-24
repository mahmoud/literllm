"""litellm's ``GoogleImageGenConfig`` map/transform steps are literllm's ``image_request`` and
``image_response``; the usage is the dict literllm's ``ImageResponse`` carries."""

import pytest

import literllm
from literllm.providers.gemini import image_request, image_response


def _body(model, params, prompt="Generate a simple app icon"):
    return image_request(model, prompt, params, api_key="k", api_base="https://x/v1beta").json


def _image_payload(**extra):
    return {
        "candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "fake-image"}}]}, **extra}],
        "usageMetadata": {
            "promptTokenCount": 35,
            "candidatesTokenCount": 1716,
            "totalTokenCount": 1751,
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 35}],
        },
    }


def test_imagen_generation_with_provider_prefix_uses_imagen_params_and_response():
    model = "imagen-4.0-generate-001"
    assert _body(model, {"n": 1, "size": "1024x1024"}) == {
        "instances": [{"prompt": "Generate a simple app icon"}],
        "parameters": {"sampleCount": 1, "aspectRatio": "1:1", "imageSize": "1K"},
    }
    result = image_response(model, {"predictions": [{"bytesBase64Encoded": "fake-imagen-image"}]})
    assert result.data[0].b64_json == "fake-imagen-image"


def test_imagen_generation_forwards_mapped_openai_size_image_size():
    assert _body("imagen-4.0-generate-001", {"size": "512x512"}) == {
        "instances": [{"prompt": "Generate a simple app icon"}],
        "parameters": {"aspectRatio": "1:1", "imageSize": "512"},
    }


def test_gemini_image_generation_usage_includes_chat_token_details():
    payload = _image_payload()
    payload["usageMetadata"]["promptTokensDetails"] = [{"modality": "TEXT", "tokenCount": 30}, {"modality": "IMAGE", "tokenCount": 5}]
    payload["usageMetadata"]["candidatesTokensDetails"] = [{"modality": "TEXT", "tokenCount": 213}, {"modality": "IMAGE", "tokenCount": 1120}]
    usage = image_response("gemini-3.1-flash-image-preview", payload).model_dump()["usage"]
    assert usage["input_tokens"] == 35
    assert usage["output_tokens"] == 1716
    assert usage["prompt_tokens"] == 35
    assert usage["completion_tokens"] == 1716
    assert usage["prompt_tokens_details"]["image_tokens"] == 5
    assert usage["completion_tokens_details"]["text_tokens"] == 596
    assert usage["completion_tokens_details"]["image_tokens"] == 1120
    assert usage["output_tokens_details"]["text_tokens"] == 596
    assert usage["output_tokens_details"]["image_tokens"] == 1120


def test_gemini_image_generation_preserves_unspecified_output_modality():
    # litellm's public ImageResponse dumps ``completion_tokens_details`` as None here and
    # ``output_tokens_details`` as the transform's ``{}``.
    usage = image_response("gemini-3.1-flash-image-preview", _image_payload()).model_dump()["usage"]
    assert usage["output_tokens_details"] == {}
    assert not usage["completion_tokens_details"]
    assert usage["output_tokens"] == 1716


def test_gemini_image_generation_response_tracks_web_search_requests():
    payload = _image_payload(groundingMetadata={"webSearchQueries": ["latest iphone", "iphone colors"]})
    assert image_response("gemini-3.1-flash-image-preview", payload).usage.web_search_requests == 2


def test_gemini_image_generation_response_without_grounding_has_no_web_search_requests():
    assert image_response("gemini-3.1-flash-image-preview", _image_payload()).usage.get("web_search_requests") is None


@pytest.mark.parametrize("predictions", [[], "", {}])
def test_imagen_generation_response_with_empty_predictions_has_no_images(predictions):
    assert image_response("imagen-4.0-generate-001", {"predictions": predictions}).data == []


def test_imagen_generation_response_keeps_predictions_without_image_bytes():
    result = image_response(
        "imagen-4.0-generate-001", {"predictions": [{"bytesBase64Encoded": "first-image"}, {"mimeType": "image/png"}]}
    )
    assert [image.b64_json for image in result.data or []] == ["first-image", None]


_GEMINI_IMAGE_MODEL = "gemini-3.1-flash-image-preview"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"candidates": []},
        {"candidates": ""},
        {"candidates": {}},
        {"candidates": [{}]},
        {"candidates": [{"content": {}}]},
        {"candidates": [{"content": {"parts": ""}}]},
        {"candidates": [{"content": {"parts": "plain text"}}]},
        {"candidates": [{"content": {"parts": {"text": "only text"}}}]},
        {"candidates": [{"content": {"parts": [{"text": "only text"}, "plain text", ["text"], [], ""]}}]},
        {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png"}}]}}]},
        {"candidates": [{"content": {"parts": [{"inlineData": "no image"}, {"inlineData": ["mimeType"]}]}}]},
        {"candidates": [{"content": {"parts": [{"inlineData": ""}, {"inlineData": []}, {"inlineData": {}}]}}]},
        {"candidates": [{"content": {"parts": [{"inline_data": {"data": "snake-case-is-not-read"}}]}}]},
    ],
)
def test_gemini_image_generation_response_without_inline_image_data_is_unprocessable(payload):
    with pytest.raises(literllm.UnprocessableEntityError):
        image_response(_GEMINI_IMAGE_MODEL, payload)


def test_gemini_image_generation_response_keeps_image_order_and_thought_signatures():
    result = image_response(
        _GEMINI_IMAGE_MODEL,
        {
            "candidates": [
                {"content": {"parts": [{"text": "caption"}, {"inlineData": {"mimeType": "image/png", "data": "first"}, "thoughtSignature": "sig-1"}, "plain text"]}},
                {"content": {"parts": [{"inlineData": {"data": "second"}}, {"inlineData": {"data": None}, "thoughtSignature": ""}, {"inlineData": {"data": "fourth"}, "thoughtSignature": {"nested": ["sig"]}}]}},
            ]
        },
    )
    assert [(image.b64_json, image.provider_specific_fields) for image in result.data or []] == [
        ("first", {"thought_signature": "sig-1"}),
        ("second", None),
        (None, None),
        ("fourth", {"thought_signature": {"nested": ["sig"]}}),
    ]


# litellm raises pydantic's ValidationError, a ValueError; literllm raises a ValueError too.
@pytest.mark.parametrize(
    ("model", "payload"),
    [
        ("imagen-4.0-generate-001", {"predictions": None}),
        ("imagen-4.0-generate-001", {"predictions": "not a list"}),
        ("imagen-4.0-generate-001", {"predictions": [{"bytesBase64Encoded": "a"}, "not an object"]}),
        ("gemini-3.1-flash-image-preview", {"usageMetadata": "not an object"}),
        ("gemini-3.1-flash-image-preview", {"usageMetadata": ["not an object"]}),
        ("imagen-4.0-generate-001", ["not an object"]),
        ("imagen-4.0-generate-001", "not an object"),
    ],
)
def test_image_generation_response_rejects_malformed_payloads_without_echoing_them(model, payload):
    with pytest.raises(ValueError) as exc_info:
        image_response(model, payload)
    assert "input_value" not in str(exc_info.value)


@pytest.mark.parametrize(
    "payload",
    [
        ["gemini-secret"],
        "gemini-secret",
        {"candidates": None},
        {"candidates": 7},
        {"candidates": "gemini-secret"},
        {"candidates": ["gemini-secret"]},
        {"candidates": [{"content": None}]},
        {"candidates": [{"content": "gemini-secret"}]},
        {"candidates": [{"content": ["gemini-secret"]}]},
        {"candidates": [{"content": {"parts": None}}]},
        {"candidates": [{"content": {"parts": [None]}}]},
        {"candidates": [{"content": {"parts": [7]}}]},
        {"candidates": [{"content": {"parts": ["inlineData gemini-secret"]}}]},
        {"candidates": [{"content": {"parts": [["inlineData", "gemini-secret"]]}}]},
        {"candidates": [{"content": {"parts": {"inlineData": "gemini-secret"}}}]},
        {"candidates": [{"content": {"parts": [{"inlineData": None}]}}]},
        {"candidates": [{"content": {"parts": [{"inlineData": 7}]}}]},
        {"candidates": [{"content": {"parts": [{"inlineData": "data gemini-secret"}]}}]},
        {"candidates": [{"content": {"parts": [{"inlineData": ["data", "gemini-secret"]}]}}]},
    ],
)
def test_gemini_image_generation_response_rejects_malformed_candidates_without_echoing_them(payload):
    with pytest.raises(ValueError) as exc_info:
        image_response(_GEMINI_IMAGE_MODEL, payload)
    assert "gemini-secret" not in str(exc_info.value)


def _rejection_text(payload):
    with pytest.raises(ValueError) as exc_info:
        image_response(_GEMINI_IMAGE_MODEL, payload)
    return str(exc_info.value)


@pytest.mark.parametrize("position", [403, 429])
@pytest.mark.parametrize("malformed_entry", [None, 7, "inlineData"])
def test_gemini_image_generation_response_rejection_text_is_the_same_wherever_the_malformed_entry_sits(position, malformed_entry):
    late_parts = [*[{"text": "caption"}] * position, malformed_entry]
    late_candidates = [*[{"finishReason": "STOP"}] * position, malformed_entry]
    assert _rejection_text({"candidates": [{"content": {"parts": late_parts}}]}) == _rejection_text(
        {"candidates": [{"content": {"parts": [malformed_entry]}}]}
    )
    assert _rejection_text({"candidates": late_candidates}) == _rejection_text({"candidates": [malformed_entry]})
