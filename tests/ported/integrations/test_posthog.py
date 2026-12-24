"""Ported from litellm tests/unit/integrations/test_posthog.py at 1.113.3.

HTTP-client patches upstream become the recording ``wire`` server here.
"""

import asyncio
import json

import pytest

from literllm.integrations.posthog import PostHogLogger


@pytest.fixture(autouse=True)
def posthog_env(monkeypatch, wire):
    monkeypatch.setenv("POSTHOG_API_KEY", "test_key")
    monkeypatch.setenv("POSTHOG_API_URL", wire.url)


def create_standard_logging_payload() -> dict:
    return {
        "id": "test_id",
        "trace_id": "test_trace_id",
        "call_type": "completion",
        "stream": False,
        "response_cost": 0.1,
        "status": "success",
        "custom_llm_provider": "openai",
        "total_tokens": 30,
        "prompt_tokens": 20,
        "completion_tokens": 10,
        "startTime": 1234567890.0,
        "endTime": 1234567891.0,
        "completionStartTime": 1234567890.5,
        "response_time": 1.0,
        "model": "gpt-5-mini",
        "model_id": "model-123",
        "api_base": "https://api.openai.com",
        "cache_hit": False,
        "saved_cache_cost": 0.0,
        "request_tags": [],
        "end_user": None,
        "messages": [{"role": "user", "content": "Hello, world!"}],
        "response": {"choices": [{"message": {"content": "Hi there!"}}]},
        "error_str": None,
        "model_parameters": {"stream": True},
    }


class FakeNonSerializable:
    """Stand-in for an object json.dumps cannot serialize."""

    token = "sk-secret"

    def __str__(self):
        return "FakeNonSerializable(token='sk-secret')"


def _batches(wire):
    return [r for r in wire.requests if r.path == "/batch/"]


def test_create_posthog_event_payload():
    posthog_logger = PostHogLogger()
    kwargs = {"standard_logging_object": create_standard_logging_payload()}

    event_payload = posthog_logger.create_posthog_event_payload(kwargs)

    assert event_payload["event"] == "$ai_generation"
    assert event_payload["properties"]["$ai_model"] == "gpt-5-mini"
    assert event_payload["properties"]["$ai_input_tokens"] == 20
    assert event_payload["properties"]["$ai_output_tokens"] == 10


def test_posthog_failure_logging():
    posthog_logger = PostHogLogger()
    standard_payload = create_standard_logging_payload()
    standard_payload["status"] = "failure"
    standard_payload["error_str"] = "Test error"

    event_payload = posthog_logger.create_posthog_event_payload({"standard_logging_object": standard_payload})

    assert event_payload["properties"]["$ai_is_error"] is True
    assert event_payload["properties"]["$ai_error"] == "Test error"


def test_posthog_embedding_event():
    posthog_logger = PostHogLogger()
    standard_payload = create_standard_logging_payload()
    standard_payload["call_type"] = "embedding"

    event_payload = posthog_logger.create_posthog_event_payload({"standard_logging_object": standard_payload})

    assert event_payload["event"] == "$ai_embedding"
    assert "$ai_output_tokens" not in event_payload["properties"]


def test_trace_id_fallback_from_standard_logging_object():
    posthog_logger = PostHogLogger()
    standard_payload = create_standard_logging_payload()
    standard_payload["trace_id"] = "test-trace-123"

    event_payload = posthog_logger.create_posthog_event_payload({"standard_logging_object": standard_payload})

    assert event_payload["properties"]["$ai_trace_id"] == "test-trace-123"
    assert event_payload["properties"]["$ai_span_id"] == "test_id"


def test_trace_id_uuid_fallback():
    posthog_logger = PostHogLogger()
    standard_payload = create_standard_logging_payload()
    del standard_payload["trace_id"]
    del standard_payload["id"]

    event_payload = posthog_logger.create_posthog_event_payload({"standard_logging_object": standard_payload})

    assert len(event_payload["properties"]["$ai_trace_id"]) == 36
    assert len(event_payload["properties"]["$ai_span_id"]) == 36
    assert "-" in event_payload["properties"]["$ai_trace_id"]


def test_distinct_id_fallback_chain():
    posthog_logger = PostHogLogger()

    standard_payload = create_standard_logging_payload()
    kwargs = {
        "standard_logging_object": standard_payload,
        "litellm_params": {"metadata": {"user_id": "metadata-user-123"}},
    }
    assert posthog_logger._get_distinct_id(standard_payload, kwargs) == "metadata-user-123"

    kwargs = {"standard_logging_object": standard_payload}
    assert posthog_logger._get_distinct_id(standard_payload, kwargs) == "test_trace_id"

    standard_payload_no_trace = create_standard_logging_payload()
    del standard_payload_no_trace["trace_id"]
    standard_payload_no_trace["end_user"] = "end-user-456"
    assert posthog_logger._get_distinct_id(standard_payload_no_trace, {}) == "end-user-456"

    standard_payload_empty = create_standard_logging_payload()
    del standard_payload_empty["trace_id"]
    del standard_payload_empty["end_user"]
    distinct_id = posthog_logger._get_distinct_id(standard_payload_empty, {})
    assert len(distinct_id) == 36
    assert "-" in distinct_id


def test_missing_standard_logging_object():
    posthog_logger = PostHogLogger()
    with pytest.raises(ValueError, match="standard_logging_object not found in kwargs"):
        posthog_logger.create_posthog_event_payload({})


def test_custom_metadata_support():
    posthog_logger = PostHogLogger()
    kwargs = {
        "standard_logging_object": create_standard_logging_payload(),
        "litellm_params": {
            "metadata": {
                "user_id": "user-123",
                "project_name": "test_project",
                "environment": "staging",
                "custom_field": "custom_value",
            }
        },
    }

    event_payload = posthog_logger.create_posthog_event_payload(kwargs)

    assert event_payload["properties"]["project_name"] == "test_project"
    assert event_payload["properties"]["environment"] == "staging"
    assert event_payload["properties"]["custom_field"] == "custom_value"
    assert event_payload["distinct_id"] == "user-123"
    assert "user_id" not in event_payload["properties"]


def test_custom_metadata_filters_internal_fields():
    posthog_logger = PostHogLogger()
    kwargs = {
        "standard_logging_object": create_standard_logging_payload(),
        "litellm_params": {
            "metadata": {
                "custom_field": "should_appear",
                "endpoint": "/chat/completions",
                "user_api_key_hash": "hash123",
                "headers": {"content-type": "application/json"},
                "model_info": {"id": "123"},
            }
        },
    }

    event_payload = posthog_logger.create_posthog_event_payload(kwargs)

    assert event_payload["properties"]["custom_field"] == "should_appear"
    assert "endpoint" not in event_payload["properties"]
    assert "user_api_key_hash" not in event_payload["properties"]
    assert "headers" not in event_payload["properties"]
    assert "model_info" not in event_payload["properties"]


def test_custom_metadata_with_no_metadata():
    posthog_logger = PostHogLogger()
    standard_payload = create_standard_logging_payload()

    event_payload = posthog_logger.create_posthog_event_payload({"standard_logging_object": standard_payload})
    assert event_payload["event"] == "$ai_generation"
    assert event_payload["properties"]["$ai_model"] == "gpt-5-mini"

    event_payload = posthog_logger.create_posthog_event_payload(
        {"standard_logging_object": standard_payload, "litellm_params": {"metadata": {}}}
    )
    assert event_payload["event"] == "$ai_generation"
    assert event_payload["properties"]["$ai_model"] == "gpt-5-mini"


def test_async_callback_atexit_handler_exists():
    posthog_logger = PostHogLogger()
    assert hasattr(posthog_logger, "_flush_on_exit")
    # Empty queue: the early-return path.
    posthog_logger._flush_on_exit()


def test_posthog_atexit_flushes_internal_queue(wire):
    posthog_logger = PostHogLogger()
    event_payload = posthog_logger.create_posthog_event_payload(
        {"standard_logging_object": create_standard_logging_payload()}
    )
    posthog_logger.log_queue.append({"event": event_payload, "api_key": "test_key", "api_url": wire.url})
    assert len(posthog_logger.log_queue) == 1

    posthog_logger._flush_on_exit()

    sent = _batches(wire)
    assert len(sent) == 1
    assert len(posthog_logger.log_queue) == 0
    assert sent[0].json() == {"api_key": "test_key", "batch": [event_payload]}


def test_safe_dumps_serialization_in_sync_log(wire):
    posthog_logger = PostHogLogger()
    kwargs = {
        "standard_logging_object": create_standard_logging_payload(),
        "litellm_params": {"metadata": {"custom_auth_obj": FakeNonSerializable()}},
        "standard_callback_dynamic_params": None,
    }

    posthog_logger.log_success_event(kwargs, None, 0.0, 0.0)

    sent = _batches(wire)
    assert len(sent) == 1
    assert sent[0].headers["content-type"] == "application/json"
    body = json.loads(sent[0].body)
    assert body["batch"][0]["properties"]["custom_auth_obj"] == "FakeNonSerializable(token='sk-secret')"


def test_safe_dumps_serialization_in_async_send_batch(wire):
    posthog_logger = PostHogLogger()
    kwargs = {
        "standard_logging_object": create_standard_logging_payload(),
        "litellm_params": {"metadata": {"custom_auth_obj": FakeNonSerializable()}},
    }
    event_payload = posthog_logger.create_posthog_event_payload(kwargs)
    posthog_logger.log_queue.append({"event": event_payload, "api_key": "test_key", "api_url": wire.url})

    asyncio.run(posthog_logger.async_send_batch())

    sent = _batches(wire)
    assert len(sent) == 1
    assert json.loads(sent[0].body)["batch"][0]["properties"]["custom_auth_obj"] == str(FakeNonSerializable())


def test_safe_dumps_serialization_in_flush_on_exit(wire):
    posthog_logger = PostHogLogger()
    kwargs = {
        "standard_logging_object": create_standard_logging_payload(),
        "litellm_params": {"metadata": {"custom_auth_obj": FakeNonSerializable()}},
    }
    event_payload = posthog_logger.create_posthog_event_payload(kwargs)
    posthog_logger.log_queue.append({"event": event_payload, "api_key": "test_key", "api_url": wire.url})

    posthog_logger._flush_on_exit()

    sent = _batches(wire)
    assert len(sent) == 1
    assert json.loads(sent[0].body)["batch"][0]["properties"]["custom_auth_obj"] == str(FakeNonSerializable())
    assert len(posthog_logger.log_queue) == 0


def test_sync_callback_not_affected_by_atexit(wire):
    posthog_logger = PostHogLogger()
    kwargs = {"standard_logging_object": create_standard_logging_payload()}

    posthog_logger.log_success_event(kwargs, None, 0.0, 0.0)

    # Sent during the call, not queued for exit.
    assert len(_batches(wire)) == 1
    assert posthog_logger.log_queue == []
