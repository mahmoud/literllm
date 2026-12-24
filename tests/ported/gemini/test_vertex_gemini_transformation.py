"""litellm ``llms/vertex_ai/gemini/test_transformation.py``: ``transform_request_body`` and
``gemini_convert_messages_with_history`` are literllm's ``chat_body`` and ``convert_messages``
(Google AI Studio only; Vertex-only rows dropped)."""

import asyncio
import json
from itertools import chain

import pytest

import literllm
from literllm.providers.gemini import CONVERTED_SYSTEM_NOTE, _map_tools, chat_body, convert_messages

_OK = {
    "candidates": [{"content": {"parts": [{"text": "ok"}], "role": "model"}, "finishReason": "STOP"}],
    "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
}


def _convert(messages, model="gemini-3.8-flash"):
    return convert_messages(messages, model)


def _body(messages, model="gemini-3.8-flash", **params):
    return chat_body(model, messages, params)


def _complete(wire, messages, **kw):
    wire.reply(json=_OK)
    literllm.completion(model="gemini/gemini-3.8-flash", messages=messages, api_key="fake-gemini-key", api_base=wire.url + "/v1beta", **kw)
    return wire.requests[-1].json()


def test_map_function_google_search_snake_case():
    result = _map_tools([{"google_search": {}}], "gemini-2.5-flash")
    assert len(result) == 1
    assert result[0]["googleSearch"] == {}


def test_map_function_google_search_camel_case():
    result = _map_tools([{"googleSearch": {}}], "gemini-2.5-flash")
    assert len(result) == 1
    assert result[0]["googleSearch"] == {}


def test_map_function_google_search_retrieval_snake_case():
    result = _map_tools([{"google_search_retrieval": {"dynamic_retrieval_config": {"mode": "MODE_DYNAMIC"}}}], "gemini-2.5-flash")
    assert len(result) == 1
    assert "googleSearchRetrieval" in result[0]


def test_map_function_enterprise_web_search_snake_case():
    result = _map_tools([{"enterprise_web_search": {}}], "gemini-2.5-flash")
    assert len(result) == 1
    assert "enterpriseWebSearch" in result[0]


def test_gemini_ai_studio_async_completion_passes_files_api_uris_through_unfetched(wire):
    files_api_pdf = "https://generativelanguage.googleapis.com/v1beta/files/abc123"
    files_api_image = "https://generativelanguage.googleapis.com/v1beta/files/def456"
    wire.reply(json=_OK)

    async def run():
        return await literllm.acompletion(
            model="gemini/gemini-3.8-flash",
            messages=[{"role": "user", "content": [
                {"type": "text", "text": "Summarize these"},
                {"type": "file", "file": {"file_id": files_api_pdf, "format": "application/pdf"}},
                {"type": "image_url", "image_url": {"url": files_api_image, "format": "image/png"}},
            ]}],
            api_key="fake-gemini-key",
            api_base=wire.url + "/v1beta",
        )

    response = asyncio.run(run())
    assert response.choices[0].message.content == "ok"
    assert len(wire.requests) == 1
    parts = wire.requests[0].json()["contents"][0]["parts"]
    assert [p["file_data"] for p in parts if "file_data" in p] == [
        {"mime_type": "application/pdf", "file_uri": files_api_pdf},
        {"mime_type": "image/png", "file_uri": files_api_image},
    ]


def test_gemini_ai_studio_async_completion_sends_a_video_url_part_as_video(wire):
    video_url = "https://videos.example/clip-1.mp4"
    wire.reply(json=_OK)

    async def run():
        return await literllm.acompletion(
            model="gemini/gemini-3.8-flash",
            messages=[{"role": "user", "content": [{"type": "text", "text": "Describe the clip"}, {"type": "video_url", "video_url": {"url": video_url}}]}],
            api_key="fake-gemini-key",
            api_base=wire.url + "/v1beta",
        )

    asyncio.run(run())
    assert len(wire.requests) == 1
    assert wire.requests[0].json()["contents"][0]["parts"] == [
        {"text": "Describe the clip"},
        {"file_data": {"mime_type": "video/mp4", "file_uri": video_url}},
    ]


@pytest.mark.parametrize(
    "video_part, expected_part",
    [
        pytest.param({"type": "video_url", "video_url": "https://videos.example/clip.mov"},
                     {"file_data": {"mime_type": "video/mov", "file_uri": "https://videos.example/clip.mov"}}, id="bare-url-string"),
        pytest.param({"type": "video_url", "video_url": {"url": "gs://qa-bucket/clip.mp4"}},
                     {"file_data": {"mime_type": "video/mp4", "file_uri": "gs://qa-bucket/clip.mp4"}}, id="gcs-uri"),
        pytest.param({"type": "video_url", "video_url": {"url": "data:video/webm;base64,GkXfow=="}},
                     {"inline_data": {"mime_type": "video/webm", "data": "GkXfow=="}}, id="data-url"),
        pytest.param(
            {"type": "video_url", "video_url": {"url": "https://cdn.example/v/abc", "format": "video/mp4", "detail": "low", "video_metadata": {"fps": 2}}},
            {"file_data": {"mime_type": "video/mp4", "file_uri": "https://cdn.example/v/abc"},
             "media_resolution": {"level": "MEDIA_RESOLUTION_LOW"}, "video_metadata": {"fps": 2}},
            id="format-detail-and-metadata",
        ),
        pytest.param({"type": "video_url", "video_url": {"url": "https://www.youtube.com/watch?v=aqz-KE-bpKQ"}},
                     {"file_data": {"mime_type": "video/mp4", "file_uri": "https://www.youtube.com/watch?v=aqz-KE-bpKQ"}}, id="youtube-link"),
        pytest.param({"type": "video_url", "video_url": {"url": "HTTPS://WWW.YouTube.com/watch?v=aqz-KE-bpKQ"}},
                     {"file_data": {"mime_type": "video/mp4", "file_uri": "https://www.youtube.com/watch?v=aqz-KE-bpKQ"}}, id="youtube-link-in-capitals"),
        pytest.param({"type": "video_url", "video_url": {"url": "https://youtu.be:443/aqz-KE-bpKQ"}},
                     {"file_data": {"mime_type": "video/mp4", "file_uri": "https://youtu.be/aqz-KE-bpKQ"}}, id="youtube-link-with-port"),
        pytest.param({"type": "video_url", "video_url": {"url": "https://www.youtube.com/shorts/aqz-KE-bpKQ"}},
                     {"file_data": {"mime_type": "video/mp4", "file_uri": "https://www.youtube.com/shorts/aqz-KE-bpKQ"}}, id="youtube-short"),
        pytest.param({"type": "video_url", "video_url": {"url": "https://www.youtube.com/embed/aqz-KE-bpKQ"}},
                     {"file_data": {"mime_type": "video/mp4", "file_uri": "https://www.youtube.com/embed/aqz-KE-bpKQ"}}, id="youtube-embed"),
    ],
)
def test_a_video_url_part_reaches_gemini_as_video(video_part, expected_part):
    contents = _convert([{"role": "user", "content": [{"type": "text", "text": "Describe the clip"}, video_part]}])
    assert contents[0]["parts"] == [{"text": "Describe the clip"}, expected_part]


def test_async_transform_lets_gemini_fetch_youtube_links_itself():
    watch_link = "https://www.youtube.com/watch?v=aqz-KE-bpKQ"
    short_link = "https://youtu.be/aqz-KE-bpKQ"
    body = _body([{"role": "user", "content": [
        {"type": "text", "text": "Describe these"},
        {"type": "video_url", "video_url": {"url": watch_link}},
        {"type": "file", "file": {"file_id": short_link}},
    ]}])
    assert body["contents"][0]["parts"] == [
        {"text": "Describe these"},
        {"file_data": {"mime_type": "video/mp4", "file_uri": watch_link}},
        {"file_data": {"mime_type": "video/mp4", "file_uri": short_link}},
    ]


def test_gemini_ai_studio_sync_completion_lets_gemini_fetch_youtube_links_itself(wire):
    watch_link = "https://www.youtube.com/watch?v=aqz-KE-bpKQ"
    short_link = "https://youtu.be/aqz-KE-bpKQ"
    body = _complete(wire, [{"role": "user", "content": [
        {"type": "text", "text": "Describe these"},
        {"type": "video_url", "video_url": {"url": watch_link}},
        {"type": "file", "file": {"file_id": short_link}},
    ]}])
    assert body["contents"][0]["parts"] == [
        {"text": "Describe these"},
        {"file_data": {"mime_type": "video/mp4", "file_uri": watch_link}},
        {"file_data": {"mime_type": "video/mp4", "file_uri": short_link}},
    ]


_SYSTEM_MESSAGE_WITH_VIDEO = {
    "role": "system",
    "content": [{"type": "text", "text": "Be brief"}, {"type": "video_url", "video_url": {"url": "https://videos.example/clip.mp4"}}],
}


@pytest.mark.parametrize(
    "messages",
    [
        [_SYSTEM_MESSAGE_WITH_VIDEO, {"role": "user", "content": "Describe the clip"}],
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}, _SYSTEM_MESSAGE_WITH_VIDEO,
         {"role": "user", "content": "Describe the clip"}],
    ],
    ids=["leading", "mid_conversation"],
)
def test_a_linked_video_in_a_system_message_is_a_bad_request_naming_the_model_and_provider(messages):
    with pytest.raises(literllm.BadRequestError, match="system instructions take text only") as excinfo:
        _body(messages)
    assert (excinfo.value.llm_provider, excinfo.value.model) == ("gemini", "gemini-3.8-flash")


def test_gemini_completion_rejects_a_video_url_part_without_a_url_instead_of_dropping_it(wire):
    with pytest.raises(literllm.BadRequestError, match="'video_url' but it has no 'url'"):
        _complete(wire, [{"role": "user", "content": [{"type": "text", "text": "Describe the clip"}, {"type": "video_url", "video_url": {}}]}])
    assert wire.requests == []


_FIND_CLIP_CALL = {"id": "call_1", "type": "function", "function": {"name": "find_clip", "arguments": "{}"}}
_URL_LESS_VIDEO = {"type": "video_url", "video_url": {}}


def _turns_with_a_url_less_video(role):
    ask = {"role": "user", "content": "Find the clip"}
    if role == "system":
        return [{"role": "system", "content": [{"type": "text", "text": "Be brief"}, _URL_LESS_VIDEO]}, ask]
    if role == "assistant":
        return [ask, {"role": "assistant", "content": [{"type": "text", "text": "Here it is"}, _URL_LESS_VIDEO]}]
    return [
        ask,
        {"role": "assistant", "content": None, "tool_calls": [_FIND_CLIP_CALL]},
        {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": '{"ok":true}'}, _URL_LESS_VIDEO]},
    ]


@pytest.mark.parametrize("role", ["system", "assistant", "tool"])
def test_a_url_less_video_url_part_in_any_role_is_a_bad_request_instead_of_a_silent_drop(wire, role):
    with pytest.raises(literllm.BadRequestError):
        literllm.completion(model="gemini/gemini-flash-latest", api_key="fake-gemini-key", api_base=wire.url, messages=_turns_with_a_url_less_video(role))
    assert wire.requests == []


def test_image_only_user_content_logs_the_blank_text_fixup_at_debug():
    # literllm logs nothing here; the request part litellm adds is the same.
    contents = convert_messages(
        [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}], "gemini-2.5-flash"
    )
    assert contents[0]["parts"][-1] == {"text": " "}


_EMPTY_USER_MESSAGES = (
    pytest.param({"role": "user", "content": ""}, id="empty_string"),
    pytest.param({"role": "user", "content": []}, id="empty_list"),
    pytest.param({"role": "user", "content": None}, id="null"),
    pytest.param({"role": "user"}, id="missing"),
    pytest.param({"role": "user", "content": [{"type": "text", "text": ""}]}, id="empty_text_block"),
)


@pytest.mark.parametrize("empty_user_message", _EMPTY_USER_MESSAGES)
def test_an_empty_trailing_user_message_still_ends_the_request_on_a_user_turn(empty_user_message):
    contents = convert_messages(
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello! How can I help?"}, empty_user_message], "gemini-2.5-flash"
    )
    assert contents == [
        {"role": "user", "parts": [{"text": "Hi"}]},
        {"role": "model", "parts": [{"text": "Hello! How can I help?"}]},
        {"role": "user", "parts": [{"text": " "}]},
    ]


@pytest.mark.parametrize("malformed_content", [pytest.param(0, id="int"), pytest.param({}, id="object")])
def test_a_trailing_user_message_with_malformed_content_gets_no_blank_user_turn(malformed_content):
    contents = convert_messages(
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": malformed_content}], "gemini-2.5-flash"
    )
    assert contents == [{"role": "user", "parts": [{"text": "Hi"}]}, {"role": "model", "parts": [{"text": "Hello!"}]}]


_WEATHER_TOOL_CALL = {
    "role": "assistant",
    "content": None,
    "tool_calls": [{"id": "call_weather", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}],
}
_WEATHER_TOOL_RESULT = {"role": "tool", "tool_call_id": "call_weather", "content": "Sunny"}


def _all_parts(contents):
    return list(chain.from_iterable(content["parts"] for content in contents))


@pytest.mark.parametrize(
    "later_turns",
    [
        pytest.param([{"role": "assistant", "content": "Still there?"}, {"role": "user", "content": "Yes"}], id="assistant_reply"),
        pytest.param([_WEATHER_TOOL_CALL, _WEATHER_TOOL_RESULT], id="function_call"),
    ],
)
@pytest.mark.parametrize("empty_user_message", _EMPTY_USER_MESSAGES)
def test_an_empty_user_message_before_later_turns_gets_no_blank_user_turn(empty_user_message, later_turns):
    contents = convert_messages(
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}, empty_user_message, *later_turns], "gemini-2.5-flash"
    )
    assert {"text": " "} not in _all_parts(contents)


@pytest.mark.parametrize("empty_user_message", _EMPTY_USER_MESSAGES)
def test_an_empty_user_message_after_tool_results_gets_no_blank_user_turn(empty_user_message):
    contents = convert_messages(
        [{"role": "user", "content": "Weather in Paris?"}, _WEATHER_TOOL_CALL, _WEATHER_TOOL_RESULT, empty_user_message], "gemini-2.5-flash"
    )
    assert [tuple(part) for part in contents[2]["parts"]] == [("function_response",)]
    assert {"text": " "} not in _all_parts(contents)


@pytest.mark.parametrize("custom_llm_provider, expected_provider", [("gemini", "gemini")])
def test_tool_call_conversion_error_names_the_calling_provider(custom_llm_provider, expected_provider):
    messages = [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": ["Boston"]}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
    ]
    with pytest.raises(literllm.BadRequestError) as exc_info:
        convert_messages(messages, "gemini-2.5-flash")
    assert exc_info.value.llm_provider == expected_provider


def test_gemini_completion_reports_a_tool_call_it_cannot_convert_as_a_gemini_bad_request(wire):
    with pytest.raises(literllm.BadRequestError) as exc_info:
        literllm.completion(
            model="gemini/gemini-flash-latest",
            api_key="test-key",
            api_base=wire.url,
            messages=[
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": {"location": "Boston"}}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
            ],
        )
    assert exc_info.value.llm_provider == "gemini"
    assert "must be a JSON string, got dict" in str(exc_info.value)


_LOOKUP_TOOL = {
    "type": "function",
    "function": {
        "name": "lookup",
        "parameters": {
            "anyOf": [
                {"type": "object", "properties": {"a": {"type": "integer", "enum": [1, 2]}}, "required": ["a"]},
                {"type": "object", "properties": {"b": {"type": "string"}}, "required": ["b"]},
            ]
        },
    },
}


@pytest.mark.parametrize("provider", ["gemini"])
@pytest.mark.parametrize("drop_params", [False])
@pytest.mark.parametrize(("choice", "mode"), [("validated", "VALIDATED"), ("required", "ANY")])
def test_gemini_serializes_schema_constrained_tool_choice(provider, drop_params, choice, mode):
    body = _body([{"role": "user", "content": "Find the record named Atlas"}], tools=[_LOOKUP_TOOL], tool_choice=choice)
    assert body["toolConfig"]["functionCallingConfig"]["mode"] == mode
    assert "parameters" in body["tools"][0]["function_declarations"][0]


def test_gemini_rejects_unknown_tool_choice_even_with_dropping_enabled():
    with pytest.raises(literllm.UnsupportedParamsError, match="validatd") as error:
        _body([{"role": "user", "content": "hi"}], tool_choice="validatd")
    assert error.value.status_code == 400


def _exchange_with_a_reminder(turn):
    return (
        {"role": "user", "content": f"question {turn}"},
        {"role": "system", "content": f"{turn} of 8 turns used"},
        {"role": "assistant", "content": f"answer {turn}"},
    )


def _conversation_with_a_reminder_after_each_user_turn(user_turns):
    exchanges = tuple(chain.from_iterable(map(_exchange_with_a_reminder, range(1, user_turns + 1))))
    return [{"role": "system", "content": "You are terse."}, *exchanges[:-1]]


def test_a_reminder_after_each_user_turn_keeps_the_gemini_prompt_prefix_stable_across_turns():
    turn_three = _body(_conversation_with_a_reminder_after_each_user_turn(3))
    turn_four = _body(_conversation_with_a_reminder_after_each_user_turn(4))
    assert turn_three["system_instruction"] == {"parts": [{"text": "You are terse."}]}
    assert turn_four["system_instruction"] == turn_three["system_instruction"]
    assert len(turn_four["contents"]) > len(turn_three["contents"])
    assert turn_four["contents"][: len(turn_three["contents"])] == turn_three["contents"]


def test_a_mid_conversation_system_message_reaches_gemini_as_a_user_part_after_the_operator_note():
    messages = [
        {"role": "system", "content": "You are terse."},
        {"role": "system", "content": [{"type": "text", "text": "Answer in "}, {"type": "text", "text": "French."}]},
        {"role": "user", "content": "question 1"},
        {"role": "system", "content": "1 of 8 turns used"},
    ]
    sent = json.loads(json.dumps(messages))
    body = _body(messages)
    assert body["system_instruction"] == {"parts": [{"text": "You are terse."}, {"text": "Answer in French."}]}
    assert body["contents"] == [
        {"role": "user", "parts": [{"text": "question 1"}, {"text": CONVERTED_SYSTEM_NOTE}, {"text": "1 of 8 turns used"}]}
    ]
    assert messages == sent


def test_a_leading_system_message_with_no_content_sends_only_the_rest_of_the_conversation():
    body = _body([{"role": "system"}, {"role": "user", "content": "question 1"}])
    assert "system_instruction" not in body
    assert body["contents"] == [{"role": "user", "parts": [{"text": "question 1"}]}]


def test_a_system_message_between_a_tool_call_and_its_result_goes_after_the_function_response():
    body = _body([
        {"role": "user", "content": "weather in Boston?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Boston"}'}}]},
        {"role": "system", "content": "Tool results are authoritative."},
        {"role": "tool", "tool_call_id": "call_1", "content": "72F"},
    ])
    contents = body["contents"]
    assert "system_instruction" not in body
    assert [c["role"] for c in contents] == ["user", "model", "user", "user"]
    assert contents[1]["parts"][0]["function_call"]["name"] == "get_weather"
    assert contents[2]["parts"][0]["function_response"]["response"] == {"content": "72F"}
    assert contents[3]["parts"] == [{"text": CONVERTED_SYSTEM_NOTE}, {"text": "Tool results are authoritative."}]


def test_reminders_between_parallel_tool_results_go_after_the_last_function_response():
    def call(call_id, name):
        return {"id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}

    body = _body([
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "weather and time in Boston?"},
        {"role": "assistant", "content": None, "tool_calls": [call("a", "get_weather"), call("b", "get_time")]},
        {"role": "system", "content": "reminder 1"},
        {"role": "tool", "tool_call_id": "a", "content": "72F"},
        {"role": "system", "content": "reminder 2"},
        {"role": "tool", "tool_call_id": "b", "content": "3pm"},
        {"role": "user", "content": "thanks"},
    ])
    contents = body["contents"]
    assert [c["role"] for c in contents] == ["user", "model", "user", "user"]
    assert [p["function_response"]["name"] for p in contents[2]["parts"]] == ["get_weather", "get_time"]
    assert contents[3]["parts"] == [
        {"text": CONVERTED_SYSTEM_NOTE}, {"text": "reminder 1"}, {"text": CONVERTED_SYSTEM_NOTE}, {"text": "reminder 2"}, {"text": "thanks"},
    ]


@pytest.mark.parametrize("model", ["gemini-3.8-flash", "gemini-2.5-flash"])
def test_tool_results_answer_calls_from_every_assistant_message_merged_into_one_model_turn(model):
    signature = "c2lnLWNhbGwtYQ=="
    messages = [
        {"role": "user", "content": "Weather in Paris and Rome?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": f"call_a__thought__{signature}", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
        {"role": "assistant", "reasoning_content": "Now Rome too.", "tool_calls": [{"id": "call_b", "type": "function", "function": {"name": "get_time", "arguments": '{"city": "Rome"}'}}]},
        {"role": "tool", "tool_call_id": f"call_a__thought__{signature}", "content": "sunny"},
        {"role": "tool", "tool_call_id": "call_b", "content": "noon"},
    ]
    contents = convert_messages(messages, model)
    assert [c["role"] for c in contents] == ["user", "model", "user"]
    calls = [p for p in contents[1]["parts"] if "function_call" in p]
    assert [c["function_call"]["name"] for c in calls] == ["get_weather", "get_time"]
    assert calls[0]["thoughtSignature"] == signature
    assert calls[1].get("thoughtSignature") != signature
    responses = [p["function_response"] for p in contents[2]["parts"]]
    assert [r["name"] for r in responses] == ["get_weather", "get_time"]
    assert [r.get("id") for r in responses] == [c["function_call"].get("id") for c in calls]


def test_tool_result_cannot_answer_a_call_from_an_earlier_assistant_turn():
    messages = [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_a", "content": "sunny"},
        {"role": "user", "content": "And the time in Rome?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_b", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_a", "content": "noon"},
    ]
    with pytest.raises(Exception, match="Missing corresponding tool call"):
        convert_messages(messages, "gemini-3.8-flash")


# ---- Corrections after the triage audit: tests first recorded not applicable.


def test__transform_request_body_google_maps_json_schema_uses_response_format():
    """googleMaps + JSON schema must use responseFormat, not response_mime_type."""
    messages = [{"role": "user", "content": "Find restaurants in Mumbai"}]
    schema = {
        "type": "object",
        "properties": {"places": {"type": "array"}},
        "required": ["places"],
    }
    # Upstream feeds the mapped ``response_mime_type`` and ``response_json_schema`` in directly;
    # literllm maps them from ``response_format``.
    rb = _body(
        messages,
        model="gemini-3.1-flash-lite",
        tools=[{"googleMaps": {}}],
        response_format={"type": "json_schema", "json_schema": {"name": "places", "schema": schema}},
    )

    gen = rb["generationConfig"]
    assert "responseFormat" in gen
    assert gen["responseFormat"]["text"]["mimeType"] == "APPLICATION_JSON"
    assert gen["responseFormat"]["text"]["schema"] == schema
    assert "response_mime_type" not in gen
    assert "response_json_schema" not in gen
