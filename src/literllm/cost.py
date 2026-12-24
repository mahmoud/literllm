"""Costs from the bundled price map, ported from litellm 1.113.3 for the four providers.

Sources: ``cost_calculator.py`` (``cost_per_token``, ``completion_cost``),
``litellm_core_utils/llm_cost_calc/utils.py`` (``billed_usage`` and the image
helpers), ``llms/{openai,anthropic,gemini}/cost_calcul*.py``, the built-in tool
costs in ``llm_cost_calc/tool_call_cost_tracking.py``, and the rate rules litellm
runs in its Rust core (``litellm/rust/crates/cost/src/quote.rs`` and
``calculate.rs``): which band a prompt reaches, which service tier's price a call
reads, and which meter a missing price borrows from.
"""

from __future__ import annotations

import math
import re

from . import _models
from .exceptions import ModelNotMappedError


def _not_mapped(model, provider):
    return ModelNotMappedError(
        f"This model isn't mapped yet. model={model}, custom_llm_provider={provider}. "
        "Add it here - https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json."
    )


# --- price-map lookup (litellm.utils._look_up_model_info) ---------------------

_DATED = re.compile(r"-\d{4}-\d{2}-\d{2}$")
_VERSION = re.compile(r"-\d+$")
_FINETUNE = re.compile(r"(:[^:]*){3}$")


def _lookup(model, provider):
    """The price-map entry litellm's ``get_model_info(model, provider)`` reads, or ``None``."""
    cost = _models.model_cost()
    split = model.split("/", 1)[1] if model.startswith(provider + "/") else model
    if provider == "gemini":
        stripped = _VERSION.sub("", split)
    elif "ft:" in split:
        stripped = _FINETUNE.sub("", split)
    else:
        stripped = _DATED.sub("", split)
    for key in (f"{provider}/{split}", model, split, f"{provider}/{stripped}", stripped):
        entry = cost.get(key)
        if isinstance(entry, dict) and entry.get("litellm_provider") == provider:
            return entry
    return None


def _info(model, provider):
    entry = _lookup(model, provider)
    if entry is None:
        raise _not_mapped(model, provider)
    return entry


# --- rates (litellm's Rust ``Quote::rate``) -----------------------------------

STANDARD = "standard"
_TIERS = {"flex": "flex", "balanced": "balanced", "priority": "priority", "fast": "priority", "ultrafast": "ultrafast"}
_BAND = re.compile(r"^(?:_above_(\d+(?:\.\d+)?)(k?)_tokens)?(?:_(flex|balanced|priority|ultrafast))?$")

TEXT_IN = "input_cost_per_token"
TEXT_OUT = "output_cost_per_token"
REASONING = "output_cost_per_reasoning_token"
CACHE_READ = "cache_read_input_token_cost"
CACHE_WRITE = "cache_creation_input_token_cost"
CACHE_WRITE_1H = "cache_creation_input_token_cost_above_1hr"
CACHE_WRITE_12H = "cache_creation_input_token_cost_above_12hr"
INPUT_TOKEN = {
    "audio": "input_cost_per_audio_token",
    "image": "input_cost_per_image_token",
    "video": "input_cost_per_video_token",
}
OUTPUT_TOKEN = {
    "audio": "output_cost_per_audio_token",
    "image": "output_cost_per_image_token",
    "video": "output_cost_per_video_token",
}
CACHE_READ_KIND = {"audio": "cache_read_input_audio_token_cost", "image": "cache_read_input_image_token_cost"}
IMAGE_UNIT = "input_cost_per_image"
AUDIO_SECOND = "input_cost_per_audio_per_second"
VIDEO_SECOND = "input_cost_per_video_per_second"
CHARACTER = "input_cost_per_character"


def _tier(service_tier):
    if not isinstance(service_tier, str):
        return STANDARD
    return _TIERS.get(service_tier.lower(), STANDARD)


def _band_floor(digits, k):
    return float(digits) * (1000 if k else 1)


class _Quote:
    """The rates of one row for one call: its tier and prompt size."""

    def __init__(self, row, tier, prompt_tokens):
        self.row = row
        self.tier = tier
        self.prompt_tokens = prompt_tokens

    def _prices(self, meter):
        """``[(tier, floor or None, rate)]`` the row lists for ``meter``."""
        out = []
        n = len(meter)
        for key, value in self.row.items():
            if not key.startswith(meter) or not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            m = _BAND.match(key[n:])
            if m is None:
                continue
            digits, k, tier = m.groups()
            out.append((tier or STANDARD, _band_floor(digits, k) if digits else None, float(value)))
        return out

    def highest(self, meter, counts=None):
        best = None
        for tier, floor, rate in self._prices(meter):
            if tier != self.tier and tier != STANDARD:
                continue
            if counts is not None and not counts(tier, floor):
                continue
            if floor is not None and not self.prompt_tokens > floor:
                continue
            key = (-1.0 if floor is None else floor, tier == self.tier)
            if best is None or key > best[0]:
                best = (key, tier, floor, rate)
        return None if best is None else (best[1], best[2], best[3])

    def listed(self, meter):
        hit = self.highest(meter)
        return None if hit is None else hit[2]

    def base(self, meter, tier):
        for t, floor, rate in self._prices(meter):
            if t == tier and floor is None:
                return rate
        return None

    def rate(self, meter):
        if meter == TEXT_IN:
            return self.listed(meter)
        if meter == TEXT_OUT:
            return self._text_output()
        if meter == REASONING:
            return self._reasoning()
        if meter == CACHE_READ:
            return _first(self.listed(meter), lambda: self.rate(TEXT_IN))
        if meter == CACHE_WRITE:
            return _first(self.listed(meter), lambda: self.rate(TEXT_IN))
        if meter in (CACHE_WRITE_1H, CACHE_WRITE_12H):
            hit = self.highest(meter, lambda tier, floor: tier == self.tier or floor is None)
            return hit[2] if hit is not None else self.rate(CACHE_WRITE)
        if meter in CACHE_READ_KIND.values():
            return _first(self.listed(meter), lambda: self.rate(CACHE_READ))
        if meter in INPUT_TOKEN.values():
            return _first(self.listed(meter), lambda: self.rate(TEXT_IN))
        if meter in OUTPUT_TOKEN.values():
            return _first(self.listed(meter), lambda: self.rate(TEXT_OUT))
        return self.base(meter, STANDARD)

    def _text_output(self):
        hit = self.highest(TEXT_OUT)
        if hit is not None and (hit[1] is not None or hit[2] != 0.0):
            return hit[2]
        image = OUTPUT_TOKEN["image"]
        borrowed = self.base(image, self.tier)
        if borrowed is None:
            borrowed = self.base(image, STANDARD)
        if borrowed is not None:
            return borrowed
        return None if hit is None else hit[2]

    def _reasoning(self):
        tier_prices_output = self.tier != STANDARD and self.base(TEXT_OUT, self.tier) is not None
        hit = self.highest(REASONING)
        if hit is not None and not (tier_prices_output and hit[0] == STANDARD and hit[1] is None):
            return hit[2]
        return self.rate(TEXT_OUT)


def _first(value, fallback):
    return value if value is not None else fallback()


# --- billed quantities (llm_cost_calc/utils.py billed_usage) ------------------


def _get(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _int(value):
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _count(value):
    return max(int(value or 0), 0)


def _billed(usage):
    """``billed_usage``: how many units of each meter a usage object bills."""
    prompt_tokens = _get(usage, "prompt_tokens") or 0
    completion_tokens = _get(usage, "completion_tokens") or 0
    ptd = _get(usage, "prompt_tokens_details")
    ctd = _get(usage, "completion_tokens_details")

    write_details = None
    if not ptd:
        cache_hit = cache_creation = 0
        cached_text = cached_audio = cached_image = 0
        text = prompt_tokens
        audio = image = video = 0
        characters = images = 0
        audio_seconds = video_seconds = 0.0
    else:
        cache_hit = _get(ptd, "cached_tokens") or 0
        cache_creation = _get(ptd, "cache_write_tokens") or _get(ptd, "cache_creation_tokens") or 0
        write_details = _get(ptd, "cache_creation_token_details") or None
        ctds = _get(ptd, "cached_tokens_details")
        cached_audio = min(_int(_get(ctds, "audio_tokens")) or 0, cache_hit)
        cached_text = min(_int(_get(ctds, "text_tokens")) or 0, cache_hit - cached_audio)
        cached_image = min(_int(_get(ctds, "image_tokens")) or 0, cache_hit - cached_audio - cached_text)
        text = max((_get(ptd, "text_tokens") or 0) - cached_text, 0)
        audio = max((_get(ptd, "audio_tokens") or 0) - cached_audio, 0)
        image = max((_get(ptd, "image_tokens") or 0) - cached_image, 0)
        v = _get(ptd, "video_tokens")
        video = v if isinstance(v, int) and v > 0 else 0
        characters = _get(ptd, "character_count") or 0
        images = _get(ptd, "image_count") or 0
        audio_seconds = float(_get(ptd, "audio_length_seconds") or 0.0)
        video_seconds = float(_get(ptd, "video_length_seconds") or 0.0)
        total = text + cache_hit + audio + cache_creation + image + video
        if (cache_hit > 0 or cache_creation > 0) and total > prompt_tokens:
            budget = max(prompt_tokens - cache_hit - cache_creation, 0)
            audio = min(audio, budget)
            image = min(image, budget - audio)
            video = min(video, budget - audio - image)
            text = budget - audio - image - video
        elif text == 0 and images == 0:
            text = max(prompt_tokens - cache_hit - audio - cache_creation - image - video, 0)

    if ctd is None:
        out_text, out_audio, out_image, out_video, reasoning = completion_tokens, 0, 0, 0, 0
    else:
        out_audio = _get(ctd, "audio_tokens") or 0
        reported_text = _get(ctd, "text_tokens") or 0
        reasoning = _get(ctd, "reasoning_tokens") or 0
        out_image = _get(ctd, "image_tokens") or 0
        v = _get(ctd, "video_tokens")
        out_video = v if isinstance(v, int) and v > 0 else 0
        other_modalities = out_audio + out_image + out_video
        # text_tokens_without_nested_reasoning (litellm/types/utils.py)
        nested = min(reasoning, reported_text, max(reported_text + reasoning + other_modalities - completion_tokens, 0))
        out_text = reported_text - nested
        others = reasoning + other_modalities
        if out_text == 0:
            out_text = max(0, completion_tokens - others) if others > 0 else completion_tokens

    one_hour = twelve_hours = short_lived = 0
    if write_details is not None:
        one_hour = _count(_get(write_details, "ephemeral_1h_input_tokens"))
        twelve_hours = _count(_get(write_details, "ephemeral_12h_input_tokens"))
        short_lived = _count(_get(write_details, "ephemeral_5m_input_tokens")) + _count(
            _get(write_details, "ephemeral_30m_input_tokens")
        )
    unattributed = max(cache_creation - short_lived - one_hour - twelve_hours, 0)
    classified = cached_text + cached_audio + cached_image
    return {
        "prompt_tokens": _count(prompt_tokens),
        "input": {"text": _count(text), "audio": _count(audio), "image": _count(image), "video": _count(video)},
        "cache_read": {
            "text": _count(cached_text + max(cache_hit - classified, 0)),
            "audio": _count(cached_audio),
            "image": _count(cached_image),
        },
        "cache_write": {"default": _count(unattributed + short_lived), "1h": one_hour, "12h": twelve_hours},
        "output": {
            "text": _count(out_text),
            "audio": _count(out_audio),
            "image": _count(out_image),
            "video": _count(out_video),
        },
        "reasoning": _count(reasoning),
        "characters": _count(characters),
        "images": _count(images),
        "audio_seconds": max(audio_seconds, 0.0),
        "video_seconds": max(video_seconds, 0.0),
    }


def _calculate(row, usage, service_tier=None):
    """``(prompt_usd, completion_usd)``: litellm's Rust ``calculate`` over one row."""
    b = _billed(usage)
    q = _Quote(row, _tier(service_tier), b["prompt_tokens"])

    def bill(meter, quantity):
        if not quantity:
            return 0.0
        rate = q.rate(meter)
        return 0.0 if rate is None else rate * quantity

    def tokens_unless(kind_meter, tokens, unit_meter, used):
        return 0 if used and q.rate(unit_meter) is not None else tokens

    inp = b["input"]
    prompt = 0.0
    prompt += bill(TEXT_IN, tokens_unless(TEXT_IN, inp["text"], CHARACTER, b["characters"] > 0))
    prompt += (
        bill(CACHE_READ, b["cache_read"]["text"])
        + bill(CACHE_READ_KIND["audio"], b["cache_read"]["audio"])
        + bill(CACHE_READ_KIND["image"], b["cache_read"]["image"])
    )
    prompt += bill(INPUT_TOKEN["audio"], tokens_unless(None, inp["audio"], AUDIO_SECOND, b["audio_seconds"] > 0))
    prompt += bill(INPUT_TOKEN["image"], tokens_unless(None, inp["image"], IMAGE_UNIT, b["images"] > 0))
    prompt += bill(INPUT_TOKEN["video"], tokens_unless(None, inp["video"], VIDEO_SECOND, b["video_seconds"] > 0))
    prompt += (
        bill(CACHE_WRITE, b["cache_write"]["default"])
        + bill(CACHE_WRITE_1H, b["cache_write"]["1h"])
        + bill(CACHE_WRITE_12H, b["cache_write"]["12h"])
    )
    prompt += bill(CHARACTER, b["characters"])
    prompt += bill(IMAGE_UNIT, b["images"])
    prompt += bill(VIDEO_SECOND, b["video_seconds"])
    prompt += bill(AUDIO_SECOND, b["audio_seconds"])
    out = b["output"]
    completion = (
        bill(TEXT_OUT, out["text"])
        + bill(OUTPUT_TOKEN["audio"], out["audio"])
        + bill(REASONING, b["reasoning"])
        + bill(OUTPUT_TOKEN["image"], out["image"])
        + bill(OUTPUT_TOKEN["video"], out["video"])
    )
    return prompt, completion


def _priced_row(entry):
    """The row as ``get_model_info`` hands it on: missing text rates read as 0."""
    if entry.get(TEXT_IN) is not None and entry.get(TEXT_OUT) is not None:
        return entry
    row = dict(entry)
    if row.get(TEXT_IN) is None:
        row[TEXT_IN] = 0
    if row.get(TEXT_OUT) is None:
        row[TEXT_OUT] = 0
    return row


def _generic(model, usage, provider, service_tier=None, entry=None):
    """``generic_cost_per_token``, with the Anthropic speed and geo uplifts."""
    if entry is None:
        entry = _info(model, provider)
    prompt, completion = _calculate(_priced_row(entry), usage, service_tier)
    if provider == "anthropic":
        uplift = _anthropic_uplift(entry, usage)
        prompt, completion = prompt * uplift, completion * uplift
    return prompt, completion


def _anthropic_uplift(entry, usage):
    pse = entry.get("provider_specific_entry") or {}
    speed = float(pse.get("fast", 1.0)) if pse and _get(usage, "speed") == "fast" else 1.0
    geo = _get(usage, "inference_geo")
    if not isinstance(geo, str) or geo.lower() in ("global", "not_available"):
        geo_mult = 1.0
    else:
        geo_mult = float(pse.get(geo.lower(), 1.0))
    return speed * geo_mult


# --- per-second pricing -------------------------------------------------------

_WALL_CLOCK_MODES = frozenset({"audio_transcription", "chat", "completion", "embedding", "responses"})


def _has_token_pricing(entry):
    return (entry.get(TEXT_IN) or 0.0) > 0 or (entry.get(TEXT_OUT) or 0.0) > 0 or entry.get("tiered_pricing") is not None


def _per_second(entry, audio_seconds):
    """``_per_second_pricing_cost_from_info`` (no response time: literllm times nothing)."""
    if _has_token_pricing(entry):
        return None
    mode = entry.get("mode")
    if mode is not None and mode not in _WALL_CLOCK_MODES:
        return None
    for key in ("cost_per_second", "input_cost_per_second", "output_cost_per_second"):
        rate = entry.get(key)
        if rate is not None:
            break
    else:
        return None
    seconds = audio_seconds if audio_seconds > 0 and mode == "audio_transcription" else 0.0
    return rate * seconds, 0.0


def _transcription_seconds_cost(entry, duration):
    """``llms/openai/cost_calculation.cost_per_second``."""
    out = entry.get("output_cost_per_second")
    if out is not None and out > 0:
        return 0.0, out * duration
    if entry.get("input_cost_per_second") is not None:
        return entry["input_cost_per_second"] * duration, 0.0
    return 0.0, 0.0


# --- cost_per_token -----------------------------------------------------------


def _resolve(model, custom_llm_provider):
    """``(provider, model)`` as litellm's ``cost_per_token`` names them for the lookup."""
    if custom_llm_provider is None:
        provider, _ = _models.split_model(model)
        return provider, model
    prefix = custom_llm_provider + "/"
    while model.startswith(prefix) and model[len(prefix) :].startswith(prefix):
        model = model[len(prefix) :]
    return custom_llm_provider, model


def cost_per_token(
    model="",
    prompt_tokens=0,
    completion_tokens=0,
    *,
    custom_llm_provider=None,
    cache_creation_input_tokens=0,
    cache_read_input_tokens=0,
    usage_object=None,
    audio_transcription_file_duration=0.0,
    service_tier=None,
):
    """``(prompt_cost_usd, completion_cost_usd)`` as litellm computes them.

    An unmapped model raises ``ModelNotMappedError``, as litellm does; a model
    string naming none of the four providers raises ``BadRequestError``.
    """
    if model is None:
        raise Exception("Invalid arg. Model cannot be none.")
    from .types import Usage

    if usage_object is None:
        usage_object = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cache_creation_input_tokens=cache_creation_input_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
        )
    provider, model = _resolve(model, custom_llm_provider)
    entry = _lookup(model, provider)
    if entry is not None:
        per_second = _per_second(entry, audio_transcription_file_duration or 0.0)
        if per_second is not None:
            return per_second
    if entry is None:
        raise _not_mapped(model, provider)
    if provider == "deepgram" and not _has_token_pricing(entry):
        return 0.0, 0.0
    return _generic(model, usage_object, provider, service_tier, entry)


# --- built-in tools (tool_call_cost_tracking.py) ------------------------------


def _web_search_requests(usage):
    return _get(_get(usage, "server_tool_use"), "web_search_requests")


def _has_annotation(response, kind):
    for choice in _get(response, "choices") or []:
        for annotation in _get(_get(choice, "message"), "annotations") or []:
            if _get(annotation, "type") == kind:
                return True
    return False


def _built_in_tools_cost(entry, provider, response, usage, web_search_options=None):
    cost = 0.0
    ptd = _get(usage, "prompt_tokens_details")
    maps = _get(ptd, "google_maps_grounding_requests")
    if maps:
        per_query = (entry.get("web_search_billing_unit") or "per_prompt") == "per_query"
        rate = entry.get("google_maps_grounding_cost_per_query")
        if rate is None:
            rate = 14e-3 if per_query else 25e-3
        cost += rate * (maps if per_query else 1)
    prompt_requests = _get(ptd, "web_search_requests")
    server_requests = _web_search_requests(usage)
    if not (_has_annotation(response, "url_citation") or prompt_requests is not None or server_requests is not None):
        return cost
    pricing = entry.get("search_context_cost_per_query") or {}
    if provider == "gemini":
        requests = prompt_requests or server_requests or 0
        per_prompt = (entry.get("web_search_billing_unit") or "per_prompt") == "per_prompt"
        billable = 1 if (requests > 0 and per_prompt) else requests
        return cost + pricing.get("search_context_size_medium", 35e-3) * billable
    if provider == "anthropic":
        if server_requests is None:
            return cost
        return cost + (pricing.get("search_context_size_medium", 0.0) or 0.0) * server_requests
    size = web_search_options.get("search_context_size") if isinstance(web_search_options, dict) else None
    per_call = pricing.get(f"search_context_size_{size}" if size in ("low", "medium", "high") else "search_context_size_medium", 0.0)
    calls = server_requests if isinstance(server_requests, int) and server_requests > 0 else 1
    return cost + per_call * calls


# --- completion_cost ----------------------------------------------------------


def _billable_tier(requested, served):
    """litellm's ``billable_service_tier``: a served tier that names a price wins,
    an explicit default served tier means standard, else the requested tier."""
    if isinstance(served, str):
        low = served.lower()
        if low in ("priority", "flex"):
            return served
        if low in ("default", "standard"):
            return None
    if isinstance(requested, str) and requested.lower() != "auto":
        return requested
    return None


def _served_tier(response, usage):
    for source in (response, usage):
        tier = _get(source, "service_tier")
        if isinstance(tier, str):
            return tier
    hidden = getattr(response, "_hidden_params", None) or {}
    traffic = (hidden.get("provider_specific_fields") or {}).get("traffic_type")
    if not traffic:
        return None
    return _GEMINI_TRAFFIC.get(str(traffic).upper(), "default")


_GEMINI_TRAFFIC = {
    "ON_DEMAND_PRIORITY": "priority",
    "FLEX": "flex",
    "BATCH": "flex",
    "ON_DEMAND_FLEX": "flex",
}


def _chat_usage(usage):
    from .types import Usage

    if usage is None:
        return Usage()
    if isinstance(usage, dict):
        return Usage(**usage)
    return usage


def _chat_cost(response, provider, model, service_tier=None, web_search_options=None):
    usage = _chat_usage(response.get("usage"))
    tier = _billable_tier(service_tier, _served_tier(response, usage))
    p, c = cost_per_token(model, custom_llm_provider=provider, usage_object=usage, service_tier=tier)
    entry = _lookup(*reversed(_resolve(model, provider)))
    tools = _built_in_tools_cost(entry, provider, response, usage, web_search_options) if entry else 0.0
    return p + c + tools


def _seconds(value):
    """A positive, finite number of seconds as a float, else ``None``."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(value) and value > 0 else None


def _transcription_duration(response):
    usage = response.get("usage")
    if _get(usage, "type") == "duration":
        seconds = _seconds(_get(usage, "seconds"))
        if seconds is not None:
            return seconds
    hidden = getattr(response, "_hidden_params", None) or {}
    return _seconds(hidden.get("audio_transcription_duration", response.get("duration"))) or 0.0


_TOKEN_RATE_KEYS = (TEXT_IN, TEXT_OUT, INPUT_TOKEN["audio"], OUTPUT_TOKEN["audio"])


def _transcription_cost(response, provider, model):
    from .types import Usage

    provider, model = _resolve(model, provider)
    entry = _info(model, provider)
    usage = response.get("usage")
    tokens = None
    if usage is not None and _get(usage, "type") != "duration":
        if _get(usage, "input_tokens") is not None or _get(usage, "output_tokens") is not None:
            details = _get(usage, "input_token_details") or _get(usage, "input_tokens_details")
            tokens = Usage(
                prompt_tokens=_get(usage, "input_tokens"),
                completion_tokens=_get(usage, "output_tokens"),
                total_tokens=_get(usage, "total_tokens"),
                prompt_tokens_details=None
                if details is None
                else {"text_tokens": _get(details, "text_tokens"), "audio_tokens": _get(details, "audio_tokens")},
            )
        elif _get(usage, "prompt_tokens") is not None:
            tokens = _chat_usage(usage)
    if tokens is not None and _uses_token_pricing(entry, tokens):
        p, c = _generic(model, tokens, provider, entry=entry)
        return p + c
    p, c = _transcription_seconds_cost(entry, _transcription_duration(response))
    return p + c


def _uses_token_pricing(entry, usage):
    declared_tokens = any(entry.get(k) is not None for k in _TOKEN_RATE_KEYS)
    declared_seconds = any(entry.get(k) is not None for k in ("input_cost_per_second", "output_cost_per_second"))
    if not declared_tokens and declared_seconds:
        return False
    ptd = _get(usage, "prompt_tokens_details")
    if ptd is not None and ((_get(ptd, "audio_tokens") or 0) > 0 or (_get(ptd, "text_tokens") or 0) > 0):
        return True
    return (_get(usage, "prompt_tokens") or 0) > 0 or (_get(usage, "completion_tokens") or 0) > 0


_IMAGE_TOKEN_RATE_KEYS = (
    TEXT_IN,
    TEXT_OUT,
    INPUT_TOKEN["image"],
    OUTPUT_TOKEN["image"],
    CACHE_READ,
    CACHE_READ_KIND["image"],
)


def _image_cost_from_usage(response, provider, model, entry):
    """``calculate_image_response_cost_from_usage``; ``None`` falls back to per-image pricing."""
    from .types import Usage

    usage = response.get("usage")
    if usage is None:
        return None
    prompt_tokens = _get(usage, "input_tokens")
    completion_tokens = _get(usage, "output_tokens")
    total_tokens = _get(usage, "total_tokens")
    if prompt_tokens is None or completion_tokens is None or total_tokens is None:
        return None
    if prompt_tokens == 0 and completion_tokens == 0 and total_tokens == 0:
        return None
    in_details = _get(usage, "input_tokens_details")
    ptd = None
    if in_details is not None:
        ptd = {
            "text_tokens": _int(_get(in_details, "text_tokens")),
            "image_tokens": _int(_get(in_details, "image_tokens")),
            "cached_tokens": _int(_get(in_details, "cached_tokens")) or 0,
            "cached_tokens_details": _get(in_details, "cached_tokens_details"),
        }
    out_details = _get(usage, "completion_tokens_details")
    if out_details is None:
        out_details = _get(usage, "output_tokens_details")
    text = _int(_get(out_details, "text_tokens")) or 0
    image = _int(_get(out_details, "image_tokens")) or 0
    audio = _int(_get(out_details, "audio_tokens")) or 0
    reasoning = _int(_get(out_details, "reasoning_tokens")) or 0
    itemized = any(_int(_get(out_details, k)) is not None for k in ("text_tokens", "image_tokens", "audio_tokens"))
    rest = max(completion_tokens - text - image - audio - reasoning, 0)
    rest_image = rest if not itemized and response.data else 0
    normalized = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        prompt_tokens_details=ptd,
        completion_tokens_details={
            "text_tokens": text + rest - rest_image,
            "image_tokens": image + rest_image,
            "reasoning_tokens": reasoning,
            "audio_tokens": audio,
        },
    )
    p, c = _generic(model, normalized, provider, _served_tier(response, None), entry=entry)
    return p + c


def _image_cost(response, provider, model):
    provider, model = _resolve(model, provider)
    if provider == "gemini":
        entry = _info(model, provider)
        web = 0.0
        requests = _get(response.get("usage"), "web_search_requests")
        if requests:
            pricing = entry.get("search_context_cost_per_query") or {}
            per_prompt = (entry.get("web_search_billing_unit") or "per_prompt") == "per_prompt"
            web = pricing.get("search_context_size_medium", 35e-3) * (1 if per_prompt else requests)
        tokens = _image_cost_from_usage(response, provider, model, entry)
        if tokens is not None:
            return tokens + web
        return (entry.get("output_cost_per_image") or 0.0) * len(response.data or []) + web
    if "gpt-image" in model.lower():
        if response.get("usage") is None:
            return 0.0
        if _get(response.get("usage"), "input_tokens") is not None:
            tokens = _image_cost_from_usage(response, provider, model, _info(model, provider))
            if tokens is not None:
                return tokens
        return 0.0
    return _default_image_cost(response, provider, model)


def _default_image_cost(response, provider, model):
    """``default_image_cost_calculator`` (DALL-E): per image or per pixel at a size and quality."""
    size = response.get("size") or "1024-x-1024"
    if "x" in size and "-x-" not in size:
        size = size.replace("x", "-x-")
    height, width = map(int, size.split("-x-"))
    quality = response.get("quality") or "standard"
    n = len(response.data) if response.data else 0
    cost = _models.model_cost()
    base = f"{size}/{model}"
    bare = model.split("/")[-1]
    candidates = (
        f"{quality}/{base}",
        f"{provider}/{quality}/{size}/{model}",
        base,
        f"high/{base}",
        f"{quality}/{size}/{bare}",
        f"{size}/{bare}",
        model,
    )
    entry = next((cost[c] for c in candidates if c in cost), None)
    if entry is None:
        raise Exception(f"Model not found in cost map. Tried checking {candidates}")
    for key, units in (
        ("input_cost_per_image", n),
        ("output_cost_per_image", n),
        ("input_cost_per_pixel", height * width * n),
    ):
        if entry.get(key) is not None:
            return entry[key] * units
    raise Exception(f"No pricing information found for model {model}. Tried checking {candidates}")


def _response_cost(response, provider, model, service_tier=None, web_search_options=None):
    from .types import ImageResponse, TranscriptionResponse

    if isinstance(response, TranscriptionResponse):
        return _transcription_cost(response, provider, model)
    if isinstance(response, ImageResponse):
        return _image_cost(response, provider, model)
    return _chat_cost(response, provider, model, service_tier, web_search_options)


def completion_cost(completion_response):
    """Total cost in USD of a response literllm returned, priced from its
    ``model`` (or the model the call named, for responses that carry none)."""
    hidden = getattr(completion_response, "_hidden_params", None) or {}
    provider = hidden.get("custom_llm_provider")
    model = completion_response.get("model") or hidden.get("model")
    if model is None:
        raise ValueError(f"Model is None and does not exist in passed completion_response. {completion_response}")
    if provider is not None and not model.startswith(provider + "/") and _lookup(model, provider) is None:
        raise _not_mapped(model, provider)
    return _response_cost(completion_response, provider, model)


def response_cost(response, *, provider, model, call_type="completion", service_tier=None, web_search_options=None):
    """The ``_hidden_params["response_cost"]`` of a response, priced from the
    model the call named: ``None`` when it is not in the price map (D9)."""
    if _lookup(model, provider) is None:
        return None
    try:
        return _response_cost(response, provider, model, service_tier, web_search_options)
    except Exception:  # noqa: BLE001  # litellm logs a pricing failure and records no cost
        return None
