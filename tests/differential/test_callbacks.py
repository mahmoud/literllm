"""Callbacks K1 to K4: the same hook, registered in both libraries."""

from __future__ import annotations

import asyncio
import json
import time

import litellm
import pytest

import literllm
from tests.differential.harness import API_KEY, _usage, base, load_reply, project_chat
from tests.differential.test_chat import MESSAGES, MODELS

COMPARED_KEYS = (
    "call_type",
    "status",
    "model",
    "custom_llm_provider",
    "messages",
    "response",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "response_cost",
    "error_str",
    "metadata",
)


@pytest.fixture(autouse=True)
def _reset_callbacks():
    yield
    litellm.callbacks = []
    literllm.callbacks = []


_RECORDERS = {}


def _recorder(lib):
    """One recorder per library for the whole module, emptied per use: litellm
    keeps the first instance of a logger class it sees and ignores later ones."""
    rec = _RECORDERS.get(lib.__name__)
    if rec is None:
        rec = _RECORDERS[lib.__name__] = _new_recorder(lib)
    rec.events.clear()
    return rec


def _new_recorder(lib):
    class Recorder(lib.CustomLogger):
        def __init__(self):
            super().__init__()
            self.events = []

        def log_success_event(self, kwargs, response_obj, start_time, end_time):
            self.events.append(("success", kwargs, response_obj))

        def log_failure_event(self, kwargs, response_obj, start_time, end_time):
            self.events.append(("failure", kwargs, response_obj))

        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            self.events.append(("async_success", kwargs, response_obj))

        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            self.events.append(("async_failure", kwargs, response_obj))

    return Recorder()


def _wait(pred, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not pred():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


def _slo_view(slo):
    view = {k: slo.get(k) for k in COMPARED_KEYS}
    if isinstance(view["response"], dict) and "choices" in view["response"]:
        view["response"] = project_chat(view["response"]) | {"response_cost": None}
    if view["error_str"] is not None:
        view["error_str"] = bool(view["error_str"])
    # litellm's metadata carries dozens of proxy keys, all empty for a library
    # call; compare what is set.
    md = view["metadata"] or {}
    view["metadata"] = {k: v for k, v in md.items() if v not in (None, [], {}, "")}
    if "usage_object" in view["metadata"]:
        # Compared field by field, as the response usage is.
        view["metadata"]["usage_object"] = _usage(view["metadata"]["usage_object"])
    return view


# litellm 1.113.3 drops async hook deliveries once a sync call has run in the
# same process (its logging worker stays bound to an earlier loop), so the
# litellm side of an async case runs in a fresh interpreter.
_LITELLM_ASYNC = r"""
import asyncio, json, sys
import litellm
provider_kw = json.loads(sys.argv[1])
events = []
class Recorder(litellm.CustomLogger):
    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        events.append(("async_success", kwargs["standard_logging_object"]))
    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        events.append(("async_failure", kwargs["standard_logging_object"]))
litellm.callbacks = [Recorder()]
async def go():
    try:
        await litellm.acompletion(**provider_kw)
    except Exception:
        pass
    for _ in range(250):
        if events:
            break
        await asyncio.sleep(0.02)
    await asyncio.sleep(0.2)
asyncio.run(go())
print(json.dumps([[t, slo] for t, slo in events], default=str))
"""


def _run_litellm_async(kw):
    import os
    import subprocess
    import sys

    env = dict(os.environ, LITELLM_LOCAL_MODEL_COST_MAP="True", LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS="True")
    out = subprocess.run(
        [sys.executable, "-c", _LITELLM_ASYNC, json.dumps(kw)], capture_output=True, text=True, env=env, timeout=60
    )
    events = json.loads(out.stdout.strip().splitlines()[-1])
    assert events, f"litellm: no callback fired\n{out.stderr[-2000:]}"
    return [(t, {"standard_logging_object": slo}, None) for t, slo in events]


def _run(lib, provider, wire, *, stream=False, async_=False, expect_error=False):
    if async_ and lib is litellm and not stream:
        return _run_litellm_async(
            dict(model=MODELS[provider], messages=MESSAGES, api_key=API_KEY, api_base=base(wire, provider))
        )
    rec = _recorder(lib)
    lib.callbacks = [rec]
    kw = dict(model=MODELS[provider], messages=MESSAGES, api_key=API_KEY, api_base=base(wire, provider))
    if stream:
        kw.update(stream=True, stream_options={"include_usage": True})
    try:
        if async_:

            async def go():
                try:
                    out = await lib.acompletion(**kw)
                    if stream:
                        out = [c async for c in out]
                finally:
                    # litellm delivers async hooks on the running loop: keep it alive.
                    for _ in range(100):
                        if rec.events:
                            break
                        await asyncio.sleep(0.02)
                return out

            asyncio.run(go())
        else:
            out = lib.completion(**kw)
            if stream:
                list(out)
    except Exception:
        if not expect_error:
            raise
    assert _wait(lambda: len(rec.events) >= 1), f"{lib.__name__}: no callback fired"
    time.sleep(0.2)  # a second event would arrive by now
    return rec.events


@pytest.mark.parametrize("async_", [False, True])
@pytest.mark.parametrize("provider", list(MODELS))
def test_k1_success_hook(wire, provider, async_):
    wire.reply(json=load_reply(f"{provider}_c1"))
    ea = _run(litellm, provider, wire, async_=async_)
    eb = _run(literllm, provider, wire, async_=async_)
    assert [e[0] for e in ea] == [e[0] for e in eb] == ["async_success" if async_ else "success"]
    assert _slo_view(ea[0][1]["standard_logging_object"]) == _slo_view(eb[0][1]["standard_logging_object"])


@pytest.mark.parametrize("provider", list(MODELS))
def test_k2_failure_hook(wire, provider):
    wire.reply(status=500, json=load_reply(f"{provider}_c12")["500"])
    ea = _run(litellm, provider, wire, expect_error=True)
    eb = _run(literllm, provider, wire, expect_error=True)
    assert [e[0] for e in ea] == [e[0] for e in eb] == ["failure"]
    assert _slo_view(ea[0][1]["standard_logging_object"]) == _slo_view(eb[0][1]["standard_logging_object"])


@pytest.mark.parametrize("provider", list(MODELS))
def test_k3_stream_fires_once_after_end(wire, provider):
    wire.reply(sse=load_reply(f"{provider}_c8"))
    ea = _run(litellm, provider, wire, stream=True)
    eb = _run(literllm, provider, wire, stream=True)
    assert [e[0] for e in ea] == [e[0] for e in eb] == ["success"]
    assert _slo_view(ea[0][1]["standard_logging_object"]) == _slo_view(eb[0][1]["standard_logging_object"])


# Per-call ids and timings. `llm_api_timing_windows` is litellm's own timing
# metadata, which its PostHog logger forwards as a custom property
# (DIVERGENCES.md D11).
POSTHOG_VOLATILE = ("$ai_trace_id", "$ai_span_id", "$ai_latency", "llm_api_timing_windows")


def _batches(wire):
    return [r.json() for r in wire.requests if r.path == "/batch/"]


def _posthog_view(body):
    out = {"api_key": body.get("api_key"), "batch": []}
    for ev in body.get("batch", []):
        props = {k: v for k, v in ev.get("properties", {}).items() if k not in POSTHOG_VOLATILE}
        choices = props.get("$ai_output_choices")
        if isinstance(choices, dict) and "choices" in choices:
            # The serialized response, compared as K1 compares it (D4: literllm's
            # plain classes dump the fields a caller reads, not every pydantic default).
            props["$ai_output_choices"] = project_chat(choices) | {"response_cost": None}
        out["batch"].append({k: v for k, v in ev.items() if k not in ("properties", "distinct_id", "timestamp", "uuid")} | {"properties": props})
    return out


@pytest.mark.parametrize("provider", list(MODELS))
def test_k4_posthog(wire, provider):
    views = []
    for lib in (litellm, literllm):
        wire.clear()
        wire.reply(json=load_reply(f"{provider}_c1"))
        lib.callbacks = ["posthog"]
        lib.completion(model=MODELS[provider], messages=MESSAGES, api_key=API_KEY, api_base=base(wire, provider))
        assert _wait(lambda: _batches(wire)), f"{lib.__name__}: no PostHog batch"
        time.sleep(0.2)
        views.append([_posthog_view(b) for b in _batches(wire)])
        lib.callbacks = []
    assert views[0] == views[1]
