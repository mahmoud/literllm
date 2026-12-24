"""litellm's ``mock_response`` (D6) becomes a canned reply on the wire server."""

import pytest

import literllm

MODEL = "gemini/gemini-2.5-flash"


def _reply(wire, text):
    wire.reply(
        json={
            "candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 2, "totalTokenCount": 4},
        }
    )


@pytest.fixture(autouse=True)
def mock_gemini_api_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-gemini-key-for-testing")


def test_gemini_completion(wire):
    _reply(wire, "Test Message")
    response = literllm.completion(
        model=MODEL, messages=[{"role": "user", "content": "Test message"}], api_base=wire.url + "/v1beta"
    )
    assert response.choices[0].message.content is not None


def test_gemini_completion_no_api_key(monkeypatch, wire):
    # D10: literllm refuses before any request instead of sending one without a key.
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(literllm.AuthenticationError) as exc_info:
        literllm.completion(model=MODEL, messages=[{"role": "user", "content": "Test message"}], api_base=wire.url)
    assert "not set" in str(exc_info.value).lower()
    assert wire.requests == []


def test_gemini_completion_no_api_key_with_mock(monkeypatch, wire):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(literllm.AuthenticationError):
        literllm.completion(model=MODEL, messages=[{"role": "user", "content": "Test message"}], api_base=wire.url)
    assert wire.requests == []


@pytest.mark.parametrize("api_key_env", ["GOOGLE_API_KEY", "GEMINI_API_KEY"])
def test_gemini_completion_both_env_vars(monkeypatch, wire, api_key_env):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv(api_key_env, f"fake-{api_key_env.lower()}-for-testing")
    _reply(wire, f"Mocked response using {api_key_env}")
    response = literllm.completion(
        model=MODEL, messages=[{"role": "user", "content": f"Test with {api_key_env}"}], api_base=wire.url + "/v1beta"
    )
    assert response["choices"][0]["message"]["content"] == f"Mocked response using {api_key_env}"
    assert wire.requests[0].headers["x-goog-api-key"] == f"fake-{api_key_env.lower()}-for-testing"
