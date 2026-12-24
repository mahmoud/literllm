"""PostHog LLM analytics logger, ported from litellm's
``integrations/posthog.py`` and ``integrations/custom_batch_logger.py``.

Sends ``$ai_generation`` events to ``{POSTHOG_API_URL}/batch/`` in PostHog's
LLM Analytics format (https://posthog.com/docs/llm-analytics/manual-capture),
prompt and response text included, as litellm does. The sync success hook
posts one event per call; the async hooks queue events and flush at
litellm's batch size and interval; anything queued at exit is flushed.
Left out (D7): litellm's mock client and per-request credentials.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import time
import uuid
from collections.abc import Mapping

from .._callbacks import CustomLogger

log = logging.getLogger("literllm")

# litellm/types/integrations/posthog.py and litellm/constants.py at 1.113.3.
POSTHOG_MAX_BATCH_SIZE = 100
DEFAULT_FLUSH_INTERVAL_SECONDS = int(os.getenv("DEFAULT_FLUSH_INTERVAL_SECONDS", "5"))

# Metadata keys litellm keeps out of the event properties.
_INTERNAL_METADATA = frozenset(
    {
        "endpoint",
        "caching_groups",
        "user_api_key_hash",
        "user_api_key_alias",
        "user_api_key_team_id",
        "user_api_key_user_id",
        "user_api_key_org_id",
        "user_api_key_team_alias",
        "user_api_key_end_user_id",
        "user_api_key_user_email",
        "user_api_key",
        "user_api_end_user_max_budget",
        "litellm_api_version",
        "global_max_parallel_requests",
        "user_api_key_team_max_budget",
        "user_api_key_team_spend",
        "user_api_key_spend",
        "user_api_key_max_budget",
        "user_api_key_model_max_budget",
        "user_api_key_metadata",
        "headers",
        "litellm_parent_otel_span",
        "requester_ip_address",
        "model_group",
        "model_group_size",
        "deployment",
        "model_info",
        "api_base",
        "hidden_params",
        "parent_run_id",
        "parent_id",
        "user_id",
    }
)


def _dumps(payload) -> str:
    return json.dumps(payload, default=str)


def _safe_get(obj, key, default=None):
    if not isinstance(obj, Mapping):
        return default
    return obj.get(key, default)


def _metadata(kwargs) -> Mapping:
    params = kwargs.get("litellm_params", {}) or {}
    return params.get("metadata", {}) or {}


class PostHogLogger(CustomLogger):
    def __init__(self, flush_interval=None, batch_size=None):
        if os.getenv("POSTHOG_API_KEY", None) is None:
            raise Exception("POSTHOG_API_KEY is not set, set 'POSTHOG_API_KEY=<>'")
        self.POSTHOG_API_KEY = os.getenv("POSTHOG_API_KEY")
        self.posthog_host = os.getenv("POSTHOG_API_URL", "https://us.i.posthog.com").rstrip("/")
        self.capture_url = f"{self.posthog_host}/batch/"
        self.log_queue: list = []
        self.flush_interval = flush_interval or DEFAULT_FLUSH_INTERVAL_SECONDS
        self.batch_size = batch_size or POSTHOG_MAX_BATCH_SIZE
        self.last_flush_time = time.time()
        self.flush_lock = None
        self._async_initialized = False
        atexit.register(self._flush_on_exit)

    # -- hooks ---------------------------------------------------------------

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        try:
            from .. import _http

            payload = {"api_key": self.POSTHOG_API_KEY, "batch": [self.create_posthog_event_payload(kwargs)]}
            response = _http.client().post(
                self.capture_url, content=_dumps(payload), headers={"Content-Type": "application/json"}
            )
            response.raise_for_status()
        except Exception as e:
            log.exception("PostHog Sync Layer Error - %s", e)

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        try:
            self._ensure_async_setup()
            await self._log_async_event(kwargs)
        except Exception as e:
            log.exception("PostHog Layer Error - %s", e)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        try:
            self._ensure_async_setup()
            await self._log_async_event(kwargs)
        except Exception as e:
            log.exception("PostHog Layer Error - %s", e)

    # -- batching ------------------------------------------------------------

    def _ensure_async_setup(self):
        if not self._async_initialized:
            import asyncio

            self.flush_lock = asyncio.Lock()
            asyncio.create_task(self.periodic_flush())
            self._async_initialized = True

    async def _log_async_event(self, kwargs):
        # Queue items keep litellm's shape: the event and the credentials it goes out with.
        self.log_queue.append(
            {
                "event": self.create_posthog_event_payload(kwargs),
                "api_key": self.POSTHOG_API_KEY,
                "api_url": self.posthog_host,
            }
        )
        if len(self.log_queue) >= self.batch_size:
            await self.flush_queue()

    async def periodic_flush(self):
        import asyncio

        while True:
            await asyncio.sleep(self.flush_interval)
            await self.flush_queue()

    async def flush_queue(self):
        if self.flush_lock is None:
            return
        async with self.flush_lock:
            if self.log_queue:
                await self.async_send_batch()
                self.log_queue.clear()
                self.last_flush_time = time.time()

    def _batches(self):
        """Queued events grouped by the credentials they go out with."""
        grouped: dict = {}
        for item in self.log_queue:
            grouped.setdefault((item["api_key"], item["api_url"]), []).append(item["event"])
        return grouped.items()

    async def async_send_batch(self):
        try:
            if not self.log_queue:
                return
            from .. import _http

            for (api_key, api_url), events in self._batches():
                response = await _http.async_client().post(
                    f"{api_url.rstrip('/')}/batch/",
                    content=_dumps({"api_key": api_key, "batch": events}),
                    headers={"Content-Type": "application/json"},
                )
                response.raise_for_status()
        except Exception as e:
            log.exception("PostHog Error sending batch API - %s", e)

    def _flush_on_exit(self):
        if not self.log_queue:
            return
        try:
            from .. import _http

            for (api_key, api_url), events in self._batches():
                response = _http.client().post(
                    f"{api_url.rstrip('/')}/batch/",
                    content=_dumps({"api_key": api_key, "batch": events}),
                    headers={"Content-Type": "application/json"},
                )
                response.raise_for_status()
            self.log_queue.clear()
        except Exception as e:
            log.error("PostHog: Error flushing events on exit: %s", e)

    # -- event shape ---------------------------------------------------------

    def create_posthog_event_payload(self, kwargs) -> dict:
        slo = kwargs.get("standard_logging_object", None)
        if slo is None:
            raise ValueError("standard_logging_object not found in kwargs")
        call_type = slo.get("call_type", "")
        event = "$ai_embedding" if call_type == "embedding" else "$ai_generation"
        return {
            "event": event,
            "properties": self._create_posthog_properties(slo, kwargs, event),
            "distinct_id": self._get_distinct_id(slo, kwargs),
        }

    def _create_posthog_properties(self, slo, kwargs, event_name) -> dict:
        props = {
            "$ai_model": _safe_get(slo, "model", ""),
            "$ai_provider": _safe_get(slo, "custom_llm_provider", ""),
        }
        messages = _safe_get(slo, "messages")
        if messages is not None:
            props["$ai_input"] = messages
        if event_name == "$ai_generation":
            response = _safe_get(slo, "response")
            if response is not None:
                props["$ai_output_choices"] = response
        props["$ai_input_tokens"] = _safe_get(slo, "prompt_tokens", 0)
        if event_name == "$ai_generation":
            props["$ai_output_tokens"] = _safe_get(slo, "completion_tokens", 0)
        cost = _safe_get(slo, "response_cost")
        if cost is not None:
            props["$ai_total_cost_usd"] = cost
        props["$ai_latency"] = _safe_get(slo, "response_time", 0.0)
        if _safe_get(slo, "status") == "failure":
            props["$ai_is_error"] = True
            error_str = _safe_get(slo, "error_str")
            if error_str is not None:
                props["$ai_error"] = error_str
        metadata = _metadata(kwargs)
        props["$ai_trace_id"] = _safe_get(slo, "trace_id", str(uuid.uuid4()))
        props["$ai_span_id"] = _safe_get(slo, "id", str(uuid.uuid4()))
        parent_id = metadata.get("parent_run_id") or metadata.get("parent_id")
        if parent_id:
            props["$ai_parent_id"] = parent_id
        if isinstance(metadata, dict):
            for key, value in metadata.items():
                if key not in _INTERNAL_METADATA:
                    props[key] = value
        return props

    def _get_distinct_id(self, slo, kwargs) -> str:
        metadata = _metadata(kwargs)
        user_id = _safe_get(metadata, "user_id")
        if user_id:
            return str(user_id)
        end_user = _safe_get(slo, "end_user")
        if end_user:
            return str(end_user)
        trace_id = _safe_get(slo, "trace_id")
        if trace_id:
            return str(trace_id)
        return str(uuid.uuid4())
