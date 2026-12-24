"""The bundled price and limits map, model strings, and the supported-params lists.

``model_prices.json`` is litellm's price map filtered to the four providers
by ``.knork/literllm/tools/prices.py``. It is read on first use, never at
import and never over the network (D5).
"""

from __future__ import annotations

import os

from . import exceptions

PROVIDERS = ("openai", "anthropic", "gemini", "deepgram")

_model_cost: dict | None = None
_rules: tuple | None = None

# litellm/utils.py _BACKFILL_MODES: the modes whose exact entries take
# fill_missing_for_providers rules.
_BACKFILL_MODES = frozenset({"chat", "responses"})


def model_cost() -> dict:
    global _model_cost, _rules
    if _model_cost is None:
        import json

        path = os.path.join(os.path.dirname(__file__), "model_prices.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        generalizations = data.pop("fallback_generalizations", None) or {}
        _rules = _compile_rules(generalizations.get("rules"))
        _model_cost = data
    return _model_cost


def _compile_rules(raw) -> tuple:
    """litellm's fallback generalizations (``litellm_core_utils/fallback_generalizations.py``):
    ``(routing, capability)`` rules. A routing rule's ``model_info`` holds only
    ``litellm_provider``; a capability rule's holds no provider. Malformed,
    mixed and ``extends`` rules are skipped, as litellm skips them."""
    import re

    routing, capability = [], []
    for rule in raw if isinstance(raw, list) else []:
        if not isinstance(rule, dict) or "extends" in rule:
            continue
        pattern, info = rule.get("pattern"), rule.get("model_info")
        if not isinstance(pattern, str) or not isinstance(info, dict):
            continue
        try:
            compiled = re.compile(pattern, re.IGNORECASE)
        except re.error:
            continue
        fill = rule.get("fill_missing_for_providers", [])
        if not isinstance(fill, (list, tuple)) or not all(isinstance(p, str) for p in fill):
            continue
        if "litellm_provider" not in info:
            capability.append((compiled, info, frozenset(fill)))
        elif isinstance(info["litellm_provider"], str) and len(info) == 1:
            routing.append((compiled, info["litellm_provider"]))
    return tuple(routing), tuple(capability)


def _generalization_rules() -> tuple:
    model_cost()
    return _rules


def match_routing(model: str) -> str | None:
    """The provider of the first routing rule matching ``model``."""
    routing, _ = _generalization_rules()
    return next((p for pat, p in routing if model and pat.search(model)), None)


def match_capabilities(model: str, provider: str | None = None, fill_only=False) -> dict | None:
    """The union, in rule order, of every capability rule matching ``model``;
    with ``fill_only``, only the rules flagged for ``provider``."""
    _, capability = _generalization_rules()
    matched = [
        info
        for pat, info, fill in capability
        if model and pat.search(model) and (not fill_only or provider in fill)
    ]
    if not matched:
        return None
    return {k: v for info in matched for k, v in info.items()}


def split_model(model: str) -> tuple[str, str]:
    """``(provider, name)`` for a model string, or ``BadRequestError``.

    ``provider/name`` with one of the four providers, or a bare name whose
    price-map entry names one of them.
    """
    if not isinstance(model, str) or not model:
        raise exceptions.BadRequestError(
            message=f"literllm supports openai, anthropic, gemini and deepgram; got {model!r}",
            llm_provider=None,
            model=model,
        )
    head, sep, rest = model.partition("/")
    if sep and head in PROVIDERS:
        return head, rest
    entry = model_cost().get(model)
    if isinstance(entry, dict) and entry.get("litellm_provider") in PROVIDERS:
        return entry["litellm_provider"], model
    if entry is None:
        routed = match_routing(model)
        if routed in PROVIDERS:
            return routed, model
    raise exceptions.BadRequestError(
        message=f"literllm supports openai, anthropic, gemini and deepgram; got {model}",
        llm_provider=None,
        model=model,
    )


# The completion keywords checked against a model's supported list; the rest
# (stream_options, extra_headers) are passed through without a check.
CHECKED_PARAMS = (
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "stop",
    "response_format",
    "tools",
    "tool_choice",
    "reasoning_effort",
    "service_tier",
    "web_search_options",
    "stream",
)


def check_params(mod, provider: str, name: str, params: dict) -> None:
    """``UnsupportedParamsError`` for a passed keyword the model's list lacks,
    as litellm does without ``drop_params``."""
    from . import exceptions

    supported = set(mod.supported_params(name))
    bad = [k for k in CHECKED_PARAMS if k in params and k not in supported]
    if bad:
        hook = getattr(mod, "unsupported_params_error", None)
        error = hook(name, bad) if hook is not None else None
        if error is not None:
            raise error
        raise exceptions.UnsupportedParamsError(
            message=f"{provider} does not support parameters: {bad}, for model={name}. To drop these, "
            "remove them from the call.",
            llm_provider=None,
            model=None,
        )


def get_max_tokens(model: str):
    """``max_output_tokens`` from the price map, as litellm's ``get_max_tokens``:
    the string as given, then the name with its provider prefix stripped
    (``deepgram/nova-2`` looks up ``nova-2``, which is not in the map)."""
    cost = model_cost()
    entry = cost.get(model)
    if entry is not None and "max_output_tokens" in entry:
        return entry["max_output_tokens"]
    try:
        _, name = split_model(model)
    except exceptions.BadRequestError:
        name = None
    entry = cost.get(name) if name is not None else None
    if entry is None:
        raise Exception(
            f"Model {model if name is None else name} isn't mapped yet. Add it here - "
            "https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json"
        )
    return entry.get("max_output_tokens")


def get_supported_openai_params(model: str, custom_llm_provider: str | None = None, request_type="chat_completion"):
    """The keywords literllm maps for this model (D8), or ``None`` when the
    provider is not one of the four."""
    from .providers import module

    if custom_llm_provider is None:
        try:
            custom_llm_provider, model = split_model(model)
        except exceptions.BadRequestError:
            return None
    elif model.startswith(custom_llm_provider + "/"):
        model = model.split("/", 1)[1]
    if custom_llm_provider not in PROVIDERS:
        return None
    return module(custom_llm_provider).supported_params(model, request_type)


def _supports(model: str, custom_llm_provider: str | None, key: str) -> bool:
    """litellm's ``supports_factory`` (``utils.py``) for the four providers: the
    entry's ``key`` is ``True``; an entry that leaves ``key`` out defers to the
    bare model name's entry. Anything unresolvable is ``False``, never an error.
    litellm's last resort, the provider's ``get_provider_info``, answers
    nothing for these four providers and is left out."""
    if custom_llm_provider is None:
        try:
            custom_llm_provider, name = split_model(model)
        except exceptions.BadRequestError:
            return False
    else:
        name = model.split("/", 1)[1] if model.startswith(custom_llm_provider + "/") else model
    if custom_llm_provider not in PROVIDERS:
        return False
    info = model_info(name, custom_llm_provider)
    if info is None:
        return False
    if info.get(key) is True:
        return True
    if info.get(key) is None:
        bare = model_cost().get(name)
        return isinstance(bare, dict) and bare.get(key) is True
    return False


def supports_function_calling(model: str, custom_llm_provider: str | None = None) -> bool:
    return _supports(model, custom_llm_provider, "supports_function_calling")


def supports_response_schema(model: str, custom_llm_provider: str | None = None) -> bool:
    return _supports(model, custom_llm_provider, "supports_response_schema")


def supports_reasoning(model: str, custom_llm_provider: str | None = None) -> bool:
    return _supports(model, custom_llm_provider, "supports_reasoning")


def model_info(model: str, provider: str | None = None) -> dict | None:
    """The price-map entry for a model string, or ``None``.

    Tried in order: the string as given, ``provider/name``, and the bare name.
    An exact entry in a chat mode takes the keys it lacks from the capability
    rules flagged for its provider; with no exact entry anywhere, the first
    candidate a capability rule matches gets the rules' union with
    ``litellm_provider`` filled in, as litellm's ``get_model_info`` does.
    """
    cost = model_cost()
    if provider is None:
        head, sep, rest = model.partition("/")
        if sep and head in PROVIDERS:
            provider, name = head, rest
        else:
            name = model
    else:
        name = model.split("/", 1)[1] if model.startswith(provider + "/") else model
    candidates = [k for k in (model, f"{provider}/{name}" if provider else None, name) if k]
    for key in candidates:
        if key in cost:
            entry = cost[key]
            if provider is None or entry.get("litellm_provider") == provider:
                mode = entry.get("mode", "chat")
                if mode in _BACKFILL_MODES and isinstance(entry.get("litellm_provider"), str):
                    fill = match_capabilities(key, entry["litellm_provider"], fill_only=True)
                    if fill:
                        return {**{k: v for k, v in fill.items() if k not in entry}, **entry}
                return entry
    if any(k in cost for k in candidates):
        return None
    for key in candidates:
        generalized = match_capabilities(key)
        if generalized is not None:
            return generalized if provider is None else {**generalized, "litellm_provider": provider}
    return None
