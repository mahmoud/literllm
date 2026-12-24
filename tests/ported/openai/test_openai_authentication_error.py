"""Ported from litellm tests/unit/llms/openai/test_openai_authentication_error.py."""

import asyncio

import pytest

import literllm


def test_openai_401_maps_to_authentication_error(wire):
    wire.reply(
        status=401,
        json={
            "error": {
                "message": "Incorrect API key provided",
                "type": "invalid_request_error",
                "param": None,
                "code": "invalid_api_key",
            }
        },
    )
    with pytest.raises(literllm.AuthenticationError) as error:
        literllm.completion(
            model="openai/migration-auth-error-model",
            messages=[{"role": "user", "content": "hello"}],
            api_key="invalid-test-key",
            api_base=wire.url + "/v1",
        )
    assert error.value.status_code == 401
    # D3: literllm's prefix names literllm.
    assert str(error.value).startswith("literllm.AuthenticationError: AuthenticationError: OpenAIException - ")
    assert "Incorrect API key provided" in str(error.value)
    assert wire.requests[0].headers["authorization"] == "Bearer invalid-test-key"


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("sync_mode", [True, False])
def test_openai_invalid_role_error_preserves_provider_fields(wire, sync_mode, stream):
    wire.reply(
        status=400,
        json={
            "error": {
                "message": "Invalid value: 'usera'. Supported values are: 'system', 'assistant', 'user'.",
                "type": "invalid_request_error",
                "param": "messages[0].role",
                "code": "invalid_value",
            }
        },
    )
    request = {
        "model": "openai/migration-invalid-role-model",
        "messages": [{"role": "usera", "content": "hi"}],
        "api_key": "test-key",
        "api_base": wire.url + "/v1",
        "stream": stream,
    }
    with pytest.raises(literllm.BadRequestError) as error:
        if sync_mode:
            literllm.completion(**request)
        else:
            asyncio.run(literllm.acompletion(**request))
    assert str(error.value).startswith("literllm.BadRequestError: OpenAIException - Invalid value")
    assert error.value.code == "invalid_value"
    assert error.value.param == "messages[0].role"
    assert error.value.type == "invalid_request_error"
    assert error.value.response.status_code == 400
