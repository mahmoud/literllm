"""Only litellm's ``gemini-generation`` route applies: literllm has no image edit and no Vertex AI."""

import pytest

import literllm
from literllm import CustomLogger

_NOT_CHARGED = (
    "Unable to show the generated image. The model could not generate the image based on the prompt provided. "
    "You will not be charged for this request. Try rephrasing the prompt."
)
_ROUTES = (pytest.param("generation", "gemini/gemini-3.1-flash-image", "gemini", id="gemini-generation"),)
_NINE_IN_SEVEN_OUT = {"promptTokenCount": 9, "candidatesTokenCount": 7, "totalTokenCount": 16}


@pytest.fixture
def request_image(wire):
    def run(route, model, reply):
        wire.reply(json=reply)
        return literllm.image_generation(
            model=model, prompt="a single small red dot", api_key="test-key", api_base=wire.url + "/v1"
        )

    return run


@pytest.mark.parametrize(("route", "model", "provider"), _ROUTES)
@pytest.mark.parametrize("finish_reason", ("IMAGE_RECITATION", "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "SAFETY"))
def test_refused_image_is_a_400_carrying_the_finish_reason_and_message(request_image, route, model, provider, finish_reason):
    with pytest.raises(literllm.ContentPolicyViolationError) as refused:
        request_image(
            route,
            model,
            {
                "candidates": [{"finishReason": finish_reason, "finishMessage": _NOT_CHARGED, "content": {"role": "model"}}],
                "usageMetadata": {"promptTokenCount": 9, "totalTokenCount": 9},
            },
        )
    assert (refused.value.status_code, refused.value.llm_provider, refused.value.provider_specific_fields) == (
        400,
        provider,
        {"finish_reason": finish_reason, "finish_message": _NOT_CHARGED},
    )
    assert f"finishReason={finish_reason}" in str(refused.value)
    assert _NOT_CHARGED not in str(refused.value)


@pytest.mark.parametrize(("route", "model", "provider"), _ROUTES)
def test_blocked_prompt_is_a_400_carrying_the_block_reason(request_image, route, model, provider):
    with pytest.raises(literllm.ContentPolicyViolationError) as blocked:
        request_image(route, model, {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT", "blockReasonMessage": "prompt not allowed"}})
    assert (blocked.value.status_code, blocked.value.llm_provider, blocked.value.provider_specific_fields) == (
        400,
        provider,
        {"block_reason": "PROHIBITED_CONTENT", "block_reason_message": "prompt not allowed"},
    )
    assert "blockReason=PROHIBITED_CONTENT" in str(blocked.value)
    assert "prompt not allowed" not in str(blocked.value)


@pytest.mark.parametrize(("route", "model", "provider"), _ROUTES)
@pytest.mark.parametrize("finish_reason", ("NO_IMAGE", "IMAGE_OTHER", "OTHER", "LANGUAGE", "STOP"))
def test_answer_without_an_image_is_a_422_that_does_not_echo_the_model_output(request_image, route, model, provider, finish_reason):
    with pytest.raises(literllm.UnprocessableEntityError) as unanswered:
        request_image(
            route,
            model,
            {"candidates": [{"finishReason": finish_reason, "content": {"parts": [{"text": "planning the dot", "thought": True}, {"text": "I can only describe a red dot."}]}}]},
        )
    assert (unanswered.value.status_code, unanswered.value.llm_provider) == (422, provider)
    assert f"finishReason={finish_reason}" in str(unanswered.value)
    assert "red dot" not in str(unanswered.value)
    assert "planning the dot" not in str(unanswered.value)


class _FailureCost(CustomLogger):
    cost = None

    def log_failure_event(self, kwargs, response_obj, start_time, end_time):
        cost = kwargs.get("response_cost")
        self.cost = float(cost) if isinstance(cost, (int, float)) else None


@pytest.mark.parametrize(("route", "model", "provider"), _ROUTES)
def test_recitation_refusal_google_does_not_charge_bills_nothing(request_image, monkeypatch, route, model, provider):
    log = _FailureCost()
    monkeypatch.setattr(literllm, "callbacks", [log])
    refused = {
        "candidates": [{"finishReason": "IMAGE_RECITATION", "finishMessage": _NOT_CHARGED, "content": {"role": "model"}}],
        "usageMetadata": _NINE_IN_SEVEN_OUT,
    }
    with pytest.raises(literllm.ContentPolicyViolationError):
        request_image(route, model, refused)
    assert log.cost == 0


@pytest.mark.parametrize(("route", "model", "provider"), _ROUTES)
def test_answer_without_candidates_is_a_422(request_image, route, model, provider):
    with pytest.raises(literllm.UnprocessableEntityError) as unanswered:
        request_image(route, model, {"candidates": [], "usageMetadata": {"promptTokenCount": 9}})
    assert (unanswered.value.status_code, unanswered.value.llm_provider) == (422, provider)
    assert "finishReason=none" in str(unanswered.value)


@pytest.mark.parametrize(("route", "model", "provider"), _ROUTES)
def test_image_next_to_a_refused_candidate_is_still_returned(request_image, route, model, provider):
    response = request_image(
        route,
        model,
        {
            "candidates": [
                {"finishReason": "IMAGE_SAFETY", "content": {"role": "model"}},
                {"finishReason": "STOP", "content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "aW1n"}}]}},
            ]
        },
    )
    assert [image.b64_json for image in response.data or []] == ["aW1n"]


class _FailureLog(CustomLogger):
    cost = None
    usage = None

    def log_failure_event(self, kwargs, response_obj, start_time, end_time):
        cost = kwargs.get("response_cost")
        self.cost = float(cost) if isinstance(cost, (int, float)) else None
        # litellm hands the usage as kwargs["combined_usage_object"]; literllm logs it in the standard object.
        self.usage = kwargs["standard_logging_object"]["metadata"].get("usage_object")


def _failure_log(request_image, monkeypatch, route, model, reply, error):
    log = _FailureLog()
    monkeypatch.setattr(literllm, "callbacks", [log])
    with pytest.raises(error):
        request_image(route, model, reply)
    return log


@pytest.mark.parametrize(("route", "model", "provider"), _ROUTES)
@pytest.mark.parametrize(
    ("reply", "error"),
    (
        pytest.param({"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "a red dot"}]}}]}, literllm.UnprocessableEntityError, id="text-only"),
        pytest.param({"candidates": [{"finishReason": "IMAGE_PROHIBITED_CONTENT", "content": {"role": "model"}}]}, literllm.ContentPolicyViolationError, id="IMAGE_PROHIBITED_CONTENT"),
        pytest.param({"candidates": [{"finishReason": "IMAGE_SAFETY", "content": {"role": "model"}}]}, literllm.ContentPolicyViolationError, id="IMAGE_SAFETY"),
        pytest.param({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}, literllm.ContentPolicyViolationError, id="blockReason"),
    ),
)
def test_answer_without_an_image_bills_its_tokens(request_image, monkeypatch, route, model, provider, reply, error):
    cost = _failure_log(request_image, monkeypatch, route, model, {**reply, "usageMetadata": _NINE_IN_SEVEN_OUT}, error).cost
    prices = literllm.model_cost[model]
    text_price = sum(literllm.cost_per_token(model=model, prompt_tokens=9, completion_tokens=7))
    image_price = text_price + 7 * (prices["output_cost_per_image_token"] - prices["output_cost_per_token"])
    assert cost is not None and text_price <= cost < image_price


@pytest.mark.parametrize(("route", "model", "provider"), _ROUTES)
def test_billed_answer_keeps_its_reasoning_and_cached_tokens_on_the_failure_log(request_image, monkeypatch, route, model, provider):
    unanswered = {
        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "a red dot"}]}}],
        "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 7, "thoughtsTokenCount": 30, "cachedContentTokenCount": 4, "totalTokenCount": 46},
    }
    usage = _failure_log(request_image, monkeypatch, route, model, unanswered, literllm.UnprocessableEntityError).usage
    assert usage is not None
    assert usage["completion_tokens_details"]["reasoning_tokens"] == 30
    assert usage["prompt_tokens_details"]["cached_tokens"] == 4
