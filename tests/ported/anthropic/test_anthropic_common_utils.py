"""Ported from litellm tests/unit/llms/anthropic/test_anthropic_common_utils.py.

``optionally_handle_anthropic_oauth``, ``get_anthropic_headers`` and
``validate_environment`` are the headers ``providers.anthropic.chat_request``
builds; calls through ``completion`` run against the ``wire`` fixture.
"""

import pytest

import literllm
from literllm.providers import anthropic, credentials
from literllm.providers.anthropic import _oauth_headers, is_oauth_key

FAKE_OAUTH_TOKEN = "sk-ant-oat01-fake-token-for-testing-123456789abcdef"
FAKE_REGULAR_KEY = "sk-ant-api03-regular-key-for-testing-123456789"

_MESSAGES = [{"role": "user", "content": "Hello"}]


def _headers(api_key, extra_headers=None, model="claude-sonnet-4-5-20250929"):
    params = {} if extra_headers is None else {"extra_headers": extra_headers}
    req = anthropic.chat_request(model, _MESSAGES, params, api_key=api_key, api_base=anthropic.DEFAULT_API_BASE, stream=False)
    return req.headers


def test_anthropic_model_not_found_maps_to_not_found_but_authentication_error_does_not(wire):
    wire.reply(status=404, json={"type": "error", "error": {"type": "not_found_error", "message": "model not found"}})
    with pytest.raises(literllm.NotFoundError):
        literllm.completion(model="anthropic/claude-opus-5", messages=_MESSAGES, api_key="test-api-key", api_base=wire.url)
    wire.reply(status=401, json={"type": "error", "error": {"type": "authentication_error", "message": "invalid key"}})
    with pytest.raises(literllm.AuthenticationError):
        literllm.completion(model="anthropic/claude-opus-5", messages=_MESSAGES, api_key="test-api-key", api_base=wire.url)


class TestOptionallyHandleAnthropicOAuth:
    @pytest.mark.parametrize("header_name", ["authorization", "Authorization", "AUTHORIZATION"])
    def test_oauth_token_in_authorization_header(self, header_name):
        headers = {header_name: f"Bearer {FAKE_OAUTH_TOKEN}"}
        betas = _oauth_headers(headers, None)
        assert betas == ["oauth-2025-04-20"]
        assert headers["anthropic-dangerous-direct-browser-access"] == "true"
        assert "x-api-key" not in headers
        assert [n for n in headers if n.lower() == "authorization"] == ["authorization"]
        assert headers["authorization"] == f"Bearer {FAKE_OAUTH_TOKEN}"
        sent = _headers(None, {header_name: f"Bearer {FAKE_OAUTH_TOKEN}"})
        assert sent["anthropic-beta"] == "oauth-2025-04-20"

    @pytest.mark.parametrize("api_key_header_name", ["x-api-key", "X-Api-Key"])
    def test_oauth_removes_x_api_key_any_casing(self, api_key_header_name):
        sent = _headers(None, {api_key_header_name: FAKE_REGULAR_KEY, "Authorization": f"Bearer {FAKE_OAUTH_TOKEN}"})
        assert [n for n in sent if n.lower() == "x-api-key"] == []
        assert [n for n in sent if n.lower() == "authorization"] == ["authorization"]
        assert sent["authorization"] == f"Bearer {FAKE_OAUTH_TOKEN}"

    def test_oauth_token_in_api_key_directly(self):
        sent = _headers(FAKE_OAUTH_TOKEN)
        assert sent["authorization"] == f"Bearer {FAKE_OAUTH_TOKEN}"
        assert sent["anthropic-beta"] == "oauth-2025-04-20"
        assert sent["anthropic-dangerous-direct-browser-access"] == "true"
        assert "x-api-key" not in sent

    def test_oauth_removes_existing_x_api_key(self):
        sent = _headers(FAKE_OAUTH_TOKEN, {"x-api-key": FAKE_OAUTH_TOKEN})
        assert "x-api-key" not in sent
        assert sent["authorization"] == f"Bearer {FAKE_OAUTH_TOKEN}"

    def test_regular_api_key_unchanged(self):
        sent = _headers(FAKE_REGULAR_KEY)
        assert sent["x-api-key"] == FAKE_REGULAR_KEY
        assert "authorization" not in sent
        assert "anthropic-dangerous-direct-browser-access" not in sent
        assert "anthropic-beta" not in sent

    def test_regular_key_in_authorization_header(self):
        sent = _headers(FAKE_REGULAR_KEY, {"authorization": f"Bearer {FAKE_REGULAR_KEY}"})
        assert sent["x-api-key"] == FAKE_REGULAR_KEY
        assert "anthropic-dangerous-direct-browser-access" not in sent

    def test_none_api_key_no_error(self):
        headers = {}
        assert _oauth_headers(headers, None) == []
        assert "authorization" not in headers


class TestGetAnthropicHeaders:
    def test_oauth_token_uses_authorization_bearer(self):
        sent = _headers(FAKE_OAUTH_TOKEN)
        assert sent["authorization"] == f"Bearer {FAKE_OAUTH_TOKEN}"
        assert sent["anthropic-dangerous-direct-browser-access"] == "true"
        assert "oauth-2025-04-20" in sent.get("anthropic-beta", "")
        assert "x-api-key" not in sent

    def test_regular_key_uses_x_api_key(self):
        sent = _headers(FAKE_REGULAR_KEY)
        assert sent["x-api-key"] == FAKE_REGULAR_KEY
        assert "authorization" not in sent
        assert "anthropic-dangerous-direct-browser-access" not in sent

    def test_custom_api_base_uses_x_api_key_when_standard_key(self):
        req = anthropic.chat_request(
            "claude-sonnet-4-5-20250929", _MESSAGES, {}, api_key=FAKE_REGULAR_KEY, api_base="https://ollama.com/", stream=False
        )
        assert req.headers["x-api-key"] == FAKE_REGULAR_KEY
        assert "authorization" not in req.headers

    def test_oauth_includes_standard_headers(self):
        sent = _headers(FAKE_OAUTH_TOKEN)
        assert sent["anthropic-version"] == "2023-06-01"
        assert sent["accept"] == "application/json"
        assert sent["content-type"] == "application/json"


class TestValidateEnvironmentOAuth:
    def test_oauth_via_authorization_header(self):
        sent = _headers(None, {"authorization": f"Bearer {FAKE_OAUTH_TOKEN}"})
        assert sent["authorization"] == f"Bearer {FAKE_OAUTH_TOKEN}"
        assert sent["anthropic-dangerous-direct-browser-access"] == "true"
        assert "oauth-2025-04-20" in sent.get("anthropic-beta", "")
        assert "x-api-key" not in sent

    def test_oauth_via_api_key_param(self):
        sent = _headers(FAKE_OAUTH_TOKEN)
        assert sent["authorization"] == f"Bearer {FAKE_OAUTH_TOKEN}"
        assert sent["anthropic-dangerous-direct-browser-access"] == "true"
        assert "x-api-key" not in sent

    def test_regular_key_via_api_key_param(self):
        sent = _headers(FAKE_REGULAR_KEY)
        assert sent["x-api-key"] == FAKE_REGULAR_KEY
        assert "authorization" not in sent


class TestIsAnthropicOAuthKey:
    def test_oauth_token_raw(self):
        assert is_oauth_key("sk-ant-oat01-abc123") is True
        assert is_oauth_key("sk-ant-oat02-xyz789") is True

    def test_oauth_token_bearer_format(self):
        assert is_oauth_key("Bearer sk-ant-oat01-abc123") is True
        assert is_oauth_key("Bearer sk-ant-oat02-xyz789") is True

    def test_non_oauth_tokens(self):
        assert is_oauth_key(None) is False
        assert is_oauth_key("") is False
        assert is_oauth_key("sk-ant-api01-abc123") is False
        assert is_oauth_key("Bearer sk-ant-api01-abc123") is False

    def test_case_sensitivity(self):
        assert is_oauth_key("sk-ant-OAT01-abc123") is False
        assert is_oauth_key("SK-ANT-OAT01-abc123") is False

    def test_just_prefix(self):
        assert is_oauth_key("sk-ant-oat") is True


def _base(monkeypatch, env, api_base=None):
    for var in ("ANTHROPIC_API_BASE", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return credentials(anthropic, "anthropic", "claude-sonnet-4-5", api_key="k", api_base=api_base)[1]


class TestGetApiBaseFallbackChain:
    def test_explicit_param_takes_precedence(self, monkeypatch):
        assert _base(monkeypatch, {}, "https://explicit.example.com") == "https://explicit.example.com"

    def test_defaults_to_anthropic_api(self, monkeypatch):
        assert _base(monkeypatch, {}) == "https://api.anthropic.com"

    def test_api_base_env_preferred_over_base_url_env(self, monkeypatch):
        env = {"ANTHROPIC_API_BASE": "https://api-base.example.com", "ANTHROPIC_BASE_URL": "https://base-url.example.com"}
        assert _base(monkeypatch, env) == "https://api-base.example.com"

    def test_falls_back_to_base_url_env(self, monkeypatch):
        assert _base(monkeypatch, {"ANTHROPIC_BASE_URL": "https://base-url.example.com"}) == "https://base-url.example.com"


class TestMalformedContentListItems:
    def test_litellm_completion_rejects_bare_string_content_item_as_bad_request(self, wire):
        with pytest.raises(literllm.BadRequestError):
            literllm.completion(
                model="anthropic/claude-haiku-4-5-20251001",
                messages=[{"role": "user", "content": ["what type of file is this?"]}],
                api_key=FAKE_REGULAR_KEY,
                api_base=wire.url,
                max_tokens=5,
            )
        assert wire.requests == []


def test_process_anthropic_headers_keeps_the_rate_limit_headers_a_provider_sends_under_openai_names():
    foundry_headers = {
        "x-ratelimit-remaining-requests": "49",
        "x-ratelimit-remaining-tokens": "49900",
        "x-ratelimit-limit-requests": "50",
        "x-ratelimit-limit-tokens": "50000",
        "apim-request-id": "req-1",
    }
    assert anthropic.process_anthropic_headers(foundry_headers) == {
        "x-ratelimit-remaining-requests": "49",
        "x-ratelimit-remaining-tokens": "49900",
        "x-ratelimit-limit-requests": "50",
        "x-ratelimit-limit-tokens": "50000",
        "llm_provider-x-ratelimit-remaining-requests": "49",
        "llm_provider-x-ratelimit-remaining-tokens": "49900",
        "llm_provider-x-ratelimit-limit-requests": "50",
        "llm_provider-x-ratelimit-limit-tokens": "50000",
        "llm_provider-apim-request-id": "req-1",
    }


def test_process_anthropic_headers_prefers_the_anthropic_rate_limit_when_both_names_are_sent(wire):
    processed = anthropic.process_anthropic_headers(
        {"x-ratelimit-remaining-tokens": "49900", "anthropic-ratelimit-tokens-remaining": "11999000"}
    )
    assert processed["x-ratelimit-remaining-tokens"] == "11999000"
    assert processed["llm_provider-x-ratelimit-remaining-tokens"] == "49900"
    wire.reply(
        headers={"content-type": "application/json", "anthropic-ratelimit-tokens-remaining": "11999000"},
        json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5",
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )
    response = literllm.completion(model="anthropic/claude-sonnet-4-5", messages=_MESSAGES, api_key="k", api_base=wire.url)
    assert response._hidden_params["additional_headers"]["x-ratelimit-remaining-tokens"] == "11999000"


# --- ANTHROPIC_AUTH_TOKEN: a bearer token when no API key is set ---

FAKE_AUTH_TOKEN = "sk-ant-aut01-fake-auth-token-for-testing-123456789"


@pytest.fixture
def clean_anthropic_env(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


class TestGetAnthropicHeadersWithAuthToken:
    def test_auth_token_uses_bearer_header(self):
        headers = _headers(anthropic.AuthToken(FAKE_AUTH_TOKEN))
        assert headers["authorization"] == f"Bearer {FAKE_AUTH_TOKEN}"
        assert "x-api-key" not in headers
        assert "anthropic-dangerous-direct-browser-access" not in headers

    def test_auth_token_includes_standard_headers(self):
        headers = _headers(anthropic.AuthToken(FAKE_AUTH_TOKEN))
        assert headers["anthropic-version"] == "2023-06-01"
        assert headers["accept"] == "application/json"
        assert headers["content-type"] == "application/json"

    def test_api_key_takes_precedence_over_auth_token(self, clean_anthropic_env):
        clean_anthropic_env.setenv("ANTHROPIC_AUTH_TOKEN", FAKE_AUTH_TOKEN)
        key, _ = credentials(anthropic, "anthropic", "m", api_key=FAKE_REGULAR_KEY)
        headers = _headers(key)
        assert headers["x-api-key"] == FAKE_REGULAR_KEY
        assert "authorization" not in headers


class TestValidateEnvironmentAuthToken:
    def test_auth_token_env_var_produces_bearer_header(self, clean_anthropic_env):
        clean_anthropic_env.setenv("ANTHROPIC_AUTH_TOKEN", FAKE_AUTH_TOKEN)
        headers = _headers(credentials(anthropic, "anthropic", "m")[0])
        assert headers["authorization"] == f"Bearer {FAKE_AUTH_TOKEN}"
        assert "x-api-key" not in headers
        assert "anthropic-dangerous-direct-browser-access" not in headers

    def test_api_key_param_takes_precedence_over_auth_token_env_var(self, clean_anthropic_env):
        clean_anthropic_env.setenv("ANTHROPIC_AUTH_TOKEN", FAKE_AUTH_TOKEN)
        headers = _headers(credentials(anthropic, "anthropic", "m", api_key=FAKE_REGULAR_KEY)[0])
        assert headers["x-api-key"] == FAKE_REGULAR_KEY
        assert "authorization" not in headers

    def test_raises_when_no_credentials(self, clean_anthropic_env):
        with pytest.raises(literllm.AuthenticationError, match=r"ANTHROPIC_API_KEY.*ANTHROPIC_AUTH_TOKEN"):
            credentials(anthropic, "anthropic", "m")

    def test_resolves_api_key_from_env_when_param_is_none(self, clean_anthropic_env):
        clean_anthropic_env.setenv("ANTHROPIC_API_KEY", FAKE_REGULAR_KEY)
        headers = _headers(credentials(anthropic, "anthropic", "m")[0])
        assert headers["x-api-key"] == FAKE_REGULAR_KEY
        assert "authorization" not in headers


class TestGetAuthToken:
    def test_returns_env_var_value(self, clean_anthropic_env):
        clean_anthropic_env.setenv("ANTHROPIC_AUTH_TOKEN", FAKE_AUTH_TOKEN)
        key = credentials(anthropic, "anthropic", "m")[0]
        assert isinstance(key, anthropic.AuthToken) and key == FAKE_AUTH_TOKEN

    def test_returns_none_when_not_set(self, clean_anthropic_env):
        assert anthropic.auth_header() is None

    def test_explicit_param_takes_precedence(self, clean_anthropic_env):
        clean_anthropic_env.setenv("ANTHROPIC_AUTH_TOKEN", FAKE_AUTH_TOKEN)
        explicit = "sk-ant-api03-explicit-override-123456789"
        assert credentials(anthropic, "anthropic", "m", api_key=explicit)[0] == explicit


class TestGetAuthHeader:
    def test_returns_x_api_key_when_api_key_provided(self, clean_anthropic_env):
        assert anthropic.auth_header(api_key=FAKE_REGULAR_KEY) == {"x-api-key": FAKE_REGULAR_KEY}

    def test_returns_x_api_key_from_env(self, clean_anthropic_env):
        clean_anthropic_env.setenv("ANTHROPIC_API_KEY", FAKE_REGULAR_KEY)
        assert anthropic.auth_header() == {"x-api-key": FAKE_REGULAR_KEY}

    def test_returns_bearer_from_auth_token_env(self, clean_anthropic_env):
        clean_anthropic_env.setenv("ANTHROPIC_AUTH_TOKEN", FAKE_AUTH_TOKEN)
        assert anthropic.auth_header() == {"authorization": f"Bearer {FAKE_AUTH_TOKEN}"}

    def test_api_key_takes_precedence_over_auth_token(self, clean_anthropic_env):
        clean_anthropic_env.setenv("ANTHROPIC_API_KEY", FAKE_REGULAR_KEY)
        clean_anthropic_env.setenv("ANTHROPIC_AUTH_TOKEN", FAKE_AUTH_TOKEN)
        assert anthropic.auth_header() == {"x-api-key": FAKE_REGULAR_KEY}

    def test_explicit_api_key_overrides_env_auth_token(self, clean_anthropic_env):
        clean_anthropic_env.setenv("ANTHROPIC_AUTH_TOKEN", FAKE_AUTH_TOKEN)
        assert anthropic.auth_header(api_key=FAKE_REGULAR_KEY) == {"x-api-key": FAKE_REGULAR_KEY}

    def test_returns_none_when_no_credentials(self, clean_anthropic_env):
        assert anthropic.auth_header() is None

    def test_oauth_token_uses_bearer_not_x_api_key(self, clean_anthropic_env):
        assert anthropic.auth_header(api_key=FAKE_OAUTH_TOKEN) == {
            "authorization": f"Bearer {FAKE_OAUTH_TOKEN}",
            "anthropic-beta": "oauth-2025-04-20",
        }

    def test_oauth_token_from_env_uses_bearer(self, clean_anthropic_env):
        clean_anthropic_env.setenv("ANTHROPIC_API_KEY", FAKE_OAUTH_TOKEN)
        assert anthropic.auth_header() == {"authorization": f"Bearer {FAKE_OAUTH_TOKEN}", "anthropic-beta": "oauth-2025-04-20"}

    def test_custom_api_base_get_auth_header_uses_x_api_key_when_standard(self, clean_anthropic_env):
        assert anthropic.auth_header(api_key=FAKE_REGULAR_KEY) == {"x-api-key": FAKE_REGULAR_KEY}


class TestGetAuthHeaderBetas:
    def test_oat_branch_carries_oauth_beta(self, clean_anthropic_env):
        assert anthropic.auth_header(api_key=FAKE_OAUTH_TOKEN) == {
            "authorization": f"Bearer {FAKE_OAUTH_TOKEN}",
            "anthropic-beta": "oauth-2025-04-20",
        }

    def test_no_credentials_still_returns_none(self, clean_anthropic_env):
        assert anthropic.auth_header() is None


# --- adaptive thinking (price map flag, aliases, fallback_generalizations) ---
# Bedrock, Vertex AI and Azure alias rows are out of scope (D1).

class TestClaudeOpus48AdaptiveThinking:
    @pytest.mark.parametrize("model", ["claude-opus-4-8", "anthropic/claude-opus-4-8"])
    def test_adaptive_thinking_detected_for_opus_4_8(self, model):
        assert anthropic._is_adaptive(model.removeprefix("anthropic/")) is True

    @pytest.mark.parametrize("model", ["claude-fable-5"])
    def test_adaptive_thinking_detected_for_fable_5(self, model):
        assert anthropic._is_adaptive(model) is True

    @pytest.mark.parametrize("model", ["claude-opus-4-6", "claude-sonnet-4-6-20260219", "claude-sonnet-4.6"])
    def test_adaptive_thinking_detected_for_opus_4_6_4_7_and_sonnet_4_6(self, model):
        assert anthropic._is_adaptive(model) is True

    @pytest.mark.parametrize("model", ["claude-fable-preview"])
    def test_unmapped_aliases_without_parseable_version_stay_non_adaptive(self, model):
        assert model not in literllm.model_cost
        assert anthropic._is_adaptive(model) is False

    @pytest.mark.parametrize(
        "model",
        ["claude-opus-5-0", "claude-opus-4-10", "claude-opus-4-8-some-future-suffix", "claude-fable-5-preview"],
    )
    def test_adaptive_thinking_version_fallback_for_unmapped_high_versions(self, model):
        assert model not in literllm.model_cost
        assert anthropic._is_adaptive(model) is True

    @pytest.mark.parametrize("model", ["claude-opus-4-0", "claude-opus-4-20250514"])
    def test_adaptive_thinking_not_detected_for_unmapped_low_versions(self, model):
        assert model not in literllm.model_cost
        assert anthropic._is_adaptive(model) is False

    @pytest.mark.parametrize("model", ["claude-opus-4-5", "claude-3-7-sonnet", "claude-3-5-haiku-20241022"])
    def test_non_adaptive_models_not_detected(self, model):
        assert anthropic._is_adaptive(model) is False


class TestDefaultSuffixAdaptiveThinking:
    @pytest.mark.parametrize(
        "model",
        ["claude-opus-4-8@default", "claude-sonnet-4-6@default", "claude-opus-4-7@default", "claude-opus-4-6@default", "claude-fable-5@default"],
    )
    def test_default_suffix_models_are_adaptive_thinking(self, model):
        assert anthropic._is_adaptive(model) is True

    @pytest.mark.parametrize(
        "model,expected_bare",
        [("claude-opus-4-8@default", "claude-opus-4-8"), ("claude-sonnet-4-6@default", "claude-sonnet-4-6")],
    )
    def test_lookup_candidates_include_bare_name(self, model, expected_bare):
        # The @version id resolves to the bare entry for its output limit.
        assert anthropic._max_output_tokens(model) == anthropic._max_output_tokens(expected_bare)


# --- replayed history: server tool calls, stale tool searches, advisor blocks ---

from typing import Final  # noqa: E402


@pytest.mark.parametrize(
    ("tool_call_id", "provider_specific_fields", "rebuilt"),
    (
        ("srvtoolu_search", {"web_search_results": [{"tool_use_id": "srvtoolu_search"}]}, True),
        ("srvtoolu_code", {"tool_results": [{"tool_use_id": "srvtoolu_code"}]}, True),
        (
            "srvtoolu_code",
            {"web_search_results": "srvtoolu_code", "tool_results": [{"tool_use_id": "srvtoolu_code"}]},
            True,
        ),
        ("srvtoolu_other", {"web_search_results": [{"tool_use_id": "srvtoolu_search"}]}, False),
        ("call_client", {"tool_results": [{"tool_use_id": "call_client"}]}, False),
        ("srvtoolu_search", {"web_search_results": ["srvtoolu_search"]}, False),
        ("srvtoolu_search", {}, False),
        ("srvtoolu_search", None, False),
        ("srvtoolu_search", [{"tool_use_id": "srvtoolu_search"}], False),
        (None, {"web_search_results": [{"tool_use_id": None}]}, False),
    ),
)
def test_tool_call_is_rebuilt_as_server_tool_use_only_with_a_stored_result(
    tool_call_id: object, provider_specific_fields: object, rebuilt: bool
) -> None:
    assert anthropic.tool_call_is_rebuilt_as_server_tool_use(tool_call_id, provider_specific_fields) is rebuilt


def test_dropping_a_stale_tool_search_keeps_every_other_turn_as_it_was_sent() -> None:
    search_use: Final = {
        "type": "server_tool_use",
        "id": "srvtoolu_01Search",
        "name": "tool_search_tool_regex",
        "input": {"pattern": "weather"},
    }
    search_result: Final = {
        "type": "tool_search_tool_result",
        "tool_use_id": "srvtoolu_01Search",
        "content": {
            "type": "tool_search_tool_search_result",
            "tool_references": [{"type": "tool_reference", "tool_name": "get_weather"}],
        },
    }
    weather_call: Final = {
        "type": "tool_use",
        "id": "toolu_01Weather",
        "name": "get_weather",
        "input": {"city": "Paris"},
    }
    messages: Final = [
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "assistant", "content": [search_use, search_result, weather_call]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01Weather", "content": "18C"}]},
        {"role": "assistant", "content": "It is 18C in Paris."},
        {"role": "user", "content": "Thanks"},
        {"role": "assistant", "content": [{"type": "text", "text": "Anything else?"}]},
        {"role": "user", "content": "And in Osaka?"},
    ]

    kept: Final = anthropic.without_stale_tool_search_results(messages, [{"name": "get_local_time"}])

    assert kept == (messages[0], {"role": "assistant", "content": [weather_call]}, *messages[2:])


def test_a_replayed_tool_search_keeps_the_tools_it_found_that_the_follow_up_still_sends() -> None:
    def reference(name: str) -> dict[str, str]:
        return {"type": "tool_reference", "tool_name": name}

    search_use: Final = {
        "type": "server_tool_use",
        "id": "srvtoolu_01Search",
        "name": "tool_search_tool_regex",
        "input": {"pattern": "weather|time"},
    }

    def search_result(*names: str) -> dict[str, object]:
        return {
            "type": "tool_search_tool_result",
            "tool_use_id": "srvtoolu_01Search",
            "content": {
                "type": "tool_search_tool_search_result",
                "tool_references": [reference(name) for name in names],
            },
        }

    weather_call: Final = {"type": "tool_use", "id": "toolu_01Weather", "name": "get_weather", "input": {"city": "Paris"}}
    messages: Final = [
        {"role": "user", "content": "What is the weather and the time in Paris?"},
        {"role": "assistant", "content": [search_use, search_result("get_weather", "get_local_time"), weather_call]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01Weather", "content": "18C"}]},
    ]

    kept: Final = anthropic.without_stale_tool_search_results(messages, [{"name": "get_weather"}, {"name": "get_news"}])

    assert kept == (
        messages[0],
        {"role": "assistant", "content": [search_use, search_result("get_weather"), weather_call]},
        messages[2],
    )


def _advisor_use(block_id: object) -> dict[str, object]:
    return {"type": "server_tool_use", "id": block_id, "name": "advisor", "input": {}}


def _advisor_result(tool_use_id: object) -> dict[str, object]:
    return {"type": "advisor_tool_result", "tool_use_id": tool_use_id, "content": "advice"}


_OK_TEXT: Final = {"type": "text", "text": "ok"}


@pytest.mark.parametrize("replace_with_text", [False, True], ids=["strip", "replace"])
@pytest.mark.parametrize(
    ("content", "expected"),
    [
        pytest.param(
            [_advisor_use("srvtoolu_1"), _advisor_result(["srvtoolu_1"]), _OK_TEXT],
            [_advisor_result(["srvtoolu_1"]), _OK_TEXT],
            id="list-tool-use-id",
        ),
        pytest.param(
            [_advisor_use(["srvtoolu_1"]), _advisor_result(["srvtoolu_1"]), _OK_TEXT],
            [_advisor_use(["srvtoolu_1"]), _advisor_result(["srvtoolu_1"]), _OK_TEXT],
            id="list-ids",
        ),
        pytest.param(
            [_advisor_use({"id": "srvtoolu_1"}), _advisor_result({"id": "srvtoolu_1"}), _OK_TEXT],
            [_advisor_use({"id": "srvtoolu_1"}), _advisor_result({"id": "srvtoolu_1"}), _OK_TEXT],
            id="object-ids",
        ),
        pytest.param(
            [_advisor_use(7), _advisor_result(7), _OK_TEXT],
            [_advisor_use(7), _advisor_result(7), _OK_TEXT],
            id="int-ids",
        ),
    ],
)
def test_strip_advisor_blocks_leaves_a_block_with_a_non_string_id_for_the_provider_to_judge(
    content: list[dict[str, object]], expected: list[dict[str, object]], replace_with_text: bool
) -> None:
    messages: Final = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": content}]

    assert anthropic.strip_advisor_blocks(messages, replace_with_text=replace_with_text) == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": expected},
    ]


def test_strip_advisor_blocks_replaces_a_string_id_exchange_beside_a_list_id_one() -> None:
    messages: Final = [
        {
            "role": "assistant",
            "content": [
                _advisor_use("srvtoolu_1"),
                _advisor_result("srvtoolu_1"),
                _advisor_use(["srvtoolu_2"]),
                _advisor_result(["srvtoolu_2"]),
                _OK_TEXT,
            ],
        }
    ]

    assert anthropic.strip_advisor_blocks(messages, replace_with_text=True) == [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "<advisor_feedback>\nadvice\n</advisor_feedback>"},
                _advisor_use(["srvtoolu_2"]),
                _advisor_result(["srvtoolu_2"]),
                _OK_TEXT,
            ],
        }
    ]


@pytest.mark.parametrize(
    ("result_content", "expected_content"),
    [
        pytest.param(
            [{"type": "image"}, {"type": "text", "text": "Use channels."}, {"type": "text", "text": "Ignored."}],
            [{"type": "text", "text": "<advisor_feedback>\nUse channels.\n</advisor_feedback>"}, _OK_TEXT],
            id="first-text-part",
        ),
        pytest.param(
            {"type": "advisor_result", "text": "Use channels."},
            [{"type": "text", "text": "<advisor_feedback>\nUse channels.\n</advisor_feedback>"}, _OK_TEXT],
            id="anthropic-advisor-result-object",
        ),
        pytest.param(7, [_OK_TEXT], id="unreadable-content"),
    ],
)
def test_strip_advisor_blocks_replaces_an_exchange_with_the_advice_its_result_content_carries(
    result_content: object, expected_content: list[dict[str, object]]
) -> None:
    result: Final = {"type": "advisor_tool_result", "tool_use_id": "srvtoolu_1", "content": result_content}
    messages: Final = [{"role": "assistant", "content": [_advisor_use("srvtoolu_1"), result, _OK_TEXT]}]

    assert anthropic.strip_advisor_blocks(messages, replace_with_text=True) == [
        {"role": "assistant", "content": expected_content}
    ]


def test_a_stale_tool_search_is_left_out_beside_blocks_with_list_ids() -> None:
    search_use: Final = {
        "type": "server_tool_use",
        "id": "srvtoolu_01Search",
        "name": "tool_search_tool_regex",
        "input": {"pattern": "gone"},
    }
    search_result: Final = {
        "type": "tool_search_tool_result",
        "tool_use_id": "srvtoolu_01Search",
        "content": {
            "type": "tool_search_tool_search_result",
            "tool_references": [{"type": "tool_reference", "tool_name": "gone_tool"}],
        },
    }
    list_id_blocks: Final = [
        _advisor_use(["srvtoolu_01A"]),
        _advisor_result(["srvtoolu_01A"]),
        {**search_result, "tool_use_id": ["srvtoolu_01Search"]},
    ]
    messages: Final = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [search_use, search_result, *list_id_blocks, _OK_TEXT]},
        {"role": "user", "content": "and now?"},
    ]

    kept: Final = anthropic.without_stale_tool_search_results(messages, [{"name": "get_weather"}])

    assert kept == (messages[0], {"role": "assistant", "content": [*list_id_blocks, _OK_TEXT]}, messages[2])
