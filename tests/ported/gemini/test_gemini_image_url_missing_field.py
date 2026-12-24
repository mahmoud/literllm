import pytest

import literllm
from literllm.providers.gemini import convert_messages


def test_missing_image_url_field_raises_bad_request_error():
    messages = [{"role": "user", "content": [{"type": "image_url"}]}]
    with pytest.raises(literllm.BadRequestError) as exc_info:
        convert_messages(messages, model="gemini-1.5-pro")
    assert "'image_url' field is missing" in str(exc_info.value)


def test_missing_url_inside_image_url_dict_raises_bad_request_error():
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"detail": "high"}}]}]
    with pytest.raises(literllm.BadRequestError) as exc_info:
        convert_messages(messages, model="gemini-1.5-pro")
    assert "'url' field is missing inside" in str(exc_info.value)


def test_explicit_null_image_url_raises_bad_request_error():
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": None}]}]
    with pytest.raises(literllm.BadRequestError) as exc_info:
        convert_messages(messages, model="gemini-1.5-pro")
    assert "'image_url' field is missing" in str(exc_info.value)


def test_empty_dict_image_url_raises_bad_request_error():
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]
    with pytest.raises(literllm.BadRequestError) as exc_info:
        convert_messages(messages, model="gemini-1.5-pro")
    assert "'url' field is missing inside" in str(exc_info.value)
