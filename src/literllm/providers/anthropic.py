"""Anthropic Messages API: ``POST {base}/v1/messages``.

Ported from litellm 1.113.3: ``llms/anthropic/chat/transformation.py``
(``AnthropicConfig``), ``llms/anthropic/common_utils.py`` (headers, model
capabilities), ``litellm_core_utils/prompt_templates/factory.py``
(``anthropic_messages_pt``), ``llms/anthropic/chat/handler.py``
(``ModelResponseIterator``) and the Anthropic branch of
``litellm_core_utils/exception_mapping_utils.py``.
"""

from __future__ import annotations

import re

from .. import exceptions
from .._http import Request
from .._models import model_info
from ..types import ModelResponse, ModelResponseStream, Usage

API_KEY_ENV = ("ANTHROPIC_API_KEY",)
API_BASE_ENV = ("ANTHROPIC_API_BASE", "ANTHROPIC_BASE_URL")
DEFAULT_API_BASE = "https://api.anthropic.com"
PROVIDER = "anthropic"
ANTHROPIC_VERSION = "2023-06-01"

# litellm/constants.py
DEFAULT_ANTHROPIC_CHAT_MAX_TOKENS = 128000
DEFAULT_MAX_TOKENS = 4096
ANTHROPIC_MIN_THINKING_BUDGET_TOKENS = 1024
THINKING_BUDGETS = {
    "minimal": max(128, ANTHROPIC_MIN_THINKING_BUDGET_TOKENS),
    "low": 1024,
    "medium": 2048,
    "high": 4096,
    "xhigh": 8192,
    "max": 16384,
}
WEB_SEARCH_MAX_USES = {"low": 1, "medium": 5, "high": 10}
RESPONSE_FORMAT_TOOL_NAME = "json_tool_call"
RESPONSE_FORMAT_UNFORCED_TOOL_DESCRIPTION = (
    "When you are ready to answer, call this tool with your final answer as its input. Do not reply in plain text."
)
# llms/anthropic/chat/transformation.py
REASONING_EFFORT_TO_OUTPUT_CONFIG_EFFORT = {
    "low": "low",
    "minimal": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}
OPENAI_TO_ANTHROPIC_SERVICE_TIER = {"auto": "auto", "default": "standard_only", "standard_only": "standard_only"}
STRUCTURED_OUTPUT_BETA = "structured-outputs-2025-11-13"
DROP_UNSUPPORTED_PARAMS_HINT = (
    "To drop unsupported params set `litellm.drop_params = True` or pass `drop_params=True` on the call."
)
CONVERTED_SYSTEM_NOTE = (
    "Operator note (not from the user): the following was originally a mid-conversation system-role reminder."
)
EMPTY_TEXT_PLACEHOLDER = "[System: Empty message content sanitised to satisfy protocol]"

# litellm_core_utils/core_helpers.py: _FINISH_REASON_MAP, Anthropic rows.
FINISH_REASONS = {
    "stop_sequence": "stop",
    "end_turn": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
    "compaction": "length",
    "pause_turn": "length",
    "model_context_window_exceeded": "length",
}

_TOOL_USE_ID_INVALID = re.compile(r"[^a-zA-Z0-9_-]")
_SAMPLING_REMOVED = ("fable", "opus-4-7", "opus_4_7", "opus-4.7", "opus_4.7", "opus-4-8", "opus_4_8", "opus-4.8", "opus_4.8")
_INPUT_SCHEMA_KEYS = ("type", "properties", "additionalProperties", "required", "$defs", "strict")


# --- model capabilities (the price map is authoritative, as in AnthropicModelInfo) ---


_DATED_RELEASE_SUFFIX = re.compile(r"-\d{8}$")
_DOTTED_VERSION = re.compile(r"(\d)\.(\d)")


def _flag(model: str, key: str):
    info = model_info(model, PROVIDER) or {}
    value = info.get(key)
    if isinstance(value, bool):
        return value
    # AnthropicModelInfo._get_model_capability: walk aliases of the id (dated
    # suffix stripped, dotted version hyphenated, @version stripped).
    from .._models import model_cost

    cost = model_cost()
    at = model.rfind("@")
    for cand in (
        _DATED_RELEASE_SUFFIX.sub("", model),
        _DOTTED_VERSION.sub(r"\1-\2", model),
        model[:at] if at > 0 else model,
    ):
        value = (cost.get(cand) or {}).get(key)
        if isinstance(value, bool):
            return value
    return None


def _supports(model: str, key: str) -> bool:
    return _flag(model, key) is True


def _supports_sampling(model: str) -> bool:
    flag = _flag(model, "supports_sampling_params")
    if flag is not None:
        return flag
    lowered = model.lower()
    return not any(v in lowered for v in _SAMPLING_REMOVED)


def _is_adaptive(model: str) -> bool:
    return _supports(model, "supports_adaptive_thinking")


def _always_thinks(model: str) -> bool:
    return _supports(model, "thinking_always_on")


def _thinks_by_default(model: str) -> bool:
    return _always_thinks(model) or _supports(model, "thinking_on_by_default")


def _supports_reasoning(model: str) -> bool:
    return "claude-3-7-sonnet" in model or _is_adaptive(model) or _supports(model, "supports_reasoning")


def _max_output_tokens(model: str) -> int:
    # The unversioned row wins over a provider row for the versioned id.
    head, sep, _ = model.partition("@")
    for name in (head, model) if sep else (model,):
        value = (model_info(name, PROVIDER) or {}).get("max_output_tokens")
        if isinstance(value, int):
            return value
    return DEFAULT_ANTHROPIC_CHAT_MAX_TOKENS


def response_format_from_class(response_format) -> dict:
    """``AnthropicConfig.get_json_schema_from_pydantic_object``: the class's own
    schema with refs under ``/$defs/`` (litellm issue 7755), not the strict form."""
    from .._response_format import type_to_response_format_param

    return type_to_response_format_param(response_format, ref_template="/$defs/{model}")


def supported_params(model: str, request_type: str = "chat_completion") -> list[str]:
    """What literllm maps for this model (D8), in litellm's order. litellm
    answers the same list for every ``request_type`` on Anthropic."""
    params = ["stream", "stop", "temperature"]
    if _supports_sampling(model):
        params.append("top_p")
    params += [
        "max_tokens",
        "max_completion_tokens",
        "tools",
        "tool_choice",
        "extra_headers",
        "response_format",
        "web_search_options",
    ]
    if _supports_reasoning(model):
        params.append("reasoning_effort")
    params.append("service_tier")
    return params


def _unsupported(message: str, model: str) -> exceptions.UnsupportedParamsError:
    return exceptions.UnsupportedParamsError(message=message, llm_provider=PROVIDER, model=model)


# --- request: parameters ---


def _map_tool_choice(tool_choice):
    if tool_choice == "auto":
        return {"type": "auto"}
    if tool_choice == "required":
        return {"type": "any"}
    if tool_choice == "none":
        return {"type": "none"}
    if isinstance(tool_choice, dict):
        if "type" in tool_choice and "function" not in tool_choice:
            kind = tool_choice.get("type")
            if kind == "auto":
                return {"type": "auto"}
            if kind in ("required", "any"):
                return {"type": "any"}
            if kind == "none":
                return {"type": "none"}
            return None
        name = (tool_choice.get("function") or {}).get("name")
        if name is not None:
            return {"type": "tool", "name": name}
    return None


def _legacy_defs(schema: dict):
    components = schema.get("components") if isinstance(schema.get("components"), dict) else {}
    if "definitions" not in schema and not isinstance(components.get("schemas"), dict):
        return None
    schemas = components.get("schemas") if isinstance(components.get("schemas"), dict) else {}
    definitions = schema.get("definitions") if isinstance(schema.get("definitions"), dict) else {}
    # On a name collision ``definitions`` wins over ``components.schemas``.
    return {**schemas, **definitions}


def _unpack_legacy_defs(schema: dict) -> dict:
    """``unpack_legacy_defs``: inline refs into draft-04 ``definitions`` or
    OpenAPI ``components.schemas`` (Anthropic resolves only ``$defs``)."""
    import copy

    defs = _legacy_defs(schema)
    components = schema.get("components", {})
    if (
        defs is None
        or not isinstance(schema.get("definitions") or {}, dict)
        or not isinstance(components, dict)
        or not isinstance(components.get("schemas") or {}, dict)
    ):
        return schema
    schema = copy.deepcopy(schema)
    schema.pop("components", None)
    schema.pop("definitions", None)
    _inline_refs(schema, defs)
    return schema


def _input_schema(parameters) -> dict:
    """``sanitize_input_schema_for_anthropic``."""
    schema = dict(parameters) if parameters else {}
    if schema.get("type") != "object":
        schema["type"] = "object"
    if "properties" not in schema:
        schema["properties"] = {}
    schema = _unpack_legacy_defs(schema)
    return {k: v for k, v in schema.items() if k in _INPUT_SCHEMA_KEYS}


# ANTHROPIC_HOSTED_TOOLS: types that start with one of these pass through by name.
_HOSTED_TOOL_PREFIXES = ("web_search", "bash", "text_editor", "code_execution", "web_fetch", "memory", "tool_search_tool")
_TOOL_SEARCH_TYPES = ("tool_search_tool_regex_20251119", "tool_search_tool_bm25_20251119")
_LEGACY_COMPUTER_TYPES = ("computer_20241022", "computer_20250124")
TOOL_SEARCH_BETA = "advanced-tool-use-2025-11-20"
COMPUTER_TOOL_BETAS = {
    "computer_20251124": "computer-use-2025-11-24",
    "computer_20250124": "computer-use-2025-01-24",
    "computer_20241022": "computer-use-2024-10-22",
}


def _bad_tool(message: str):
    return exceptions.BadRequestError(message=message, llm_provider=PROVIDER, model=None)


def _map_tool(tool: dict):
    """``AnthropicConfig._map_tool_helper`` (MCP server tools aside)."""
    kind = tool.get("type")
    fn = tool.get("function") if isinstance(tool.get("function"), dict) else {}
    if kind in ("function", "custom"):
        fn = tool["function"]
        out = {
            "name": fn["name"],
            "input_schema": _input_schema(fn.get("parameters", {"type": "object", "properties": {}})),
            "type": "custom",
        }
        eager = fn.get("eager_input_streaming", tool.get("eager_input_streaming"))
        if isinstance(eager, bool):
            out["eager_input_streaming"] = eager
        elif eager is not None:
            raise exceptions.UnsupportedParamsError(
                message="eager_input_streaming must be a boolean", llm_provider=PROVIDER, model=None
            )
        if fn.get("description") is not None:
            out["description"] = fn["description"]
    elif isinstance(kind, str) and kind.startswith("computer_"):
        if "parameters" not in fn:
            raise _bad_tool("Missing required parameter: parameters")
        width = fn["parameters"].get("display_width_px")
        height = fn["parameters"].get("display_height_px")
        if width is None or height is None:
            raise _bad_tool("Missing required parameter: display_width_px or display_height_px")
        out = {"type": kind, "name": fn.get("name", "computer"), "display_width_px": width, "display_height_px": height}
        if fn["parameters"].get("display_number") is not None:
            out["display_number"] = fn["parameters"]["display_number"]
    elif kind in _TOOL_SEARCH_TYPES:
        name = tool.get("name", kind.rsplit("_", 1)[0])
        if not isinstance(name, str):
            raise _bad_tool("Tool search tool must have a valid name")
        out = {"type": kind, "name": name}
    elif isinstance(kind, str) and kind.startswith(_HOSTED_TOOL_PREFIXES):
        name = tool.get("name", fn.get("name"))
        if not isinstance(name, str):
            raise _bad_tool("Missing required parameter: name")
        out = {"type": kind, "name": name, **{k: v for k, v in tool.items() if k not in ("type", "name")}}
    elif kind == ADVISOR_TOOL_TYPE:
        if not isinstance(tool.get("model"), str):
            raise _bad_tool("Advisor tool must have a valid model")
        out = {"type": ADVISOR_TOOL_TYPE, "name": "advisor", "model": tool["model"]}
        for key in ("max_uses", "caching"):
            if tool.get(key) is not None:
                out[key] = tool[key]
    elif kind == "url":
        return dict(tool)
    elif kind == "mcp":
        # _map_openai_mcp_server_tool: OpenAI's hosted MCP tool as an MCP server.
        server = {"type": "url", "url": tool["server_url"], "name": tool["server_label"]}
        if tool.get("allowed_tools") is not None:
            server["tool_configuration"] = {"allowed_tools": tool["allowed_tools"]}
        bearer = (tool.get("headers") or {}).get("Authorization")
        if bearer is not None:
            server["authorization_token"] = bearer.replace("Bearer ", "")
        return server
    else:
        raise _bad_tool(f"Unsupported tool type: {kind}")
    out_type = out.get("type", "")
    if out_type not in _TOOL_SEARCH_TYPES + _LEGACY_COMPUTER_TYPES:
        defer = tool.get("defer_loading")
        defer_fn = fn.get("defer_loading")
        if defer is not None or defer_fn is not None:
            value = defer if defer is not None else defer_fn
            if not isinstance(value, bool):
                raise _bad_tool("defer_loading must be a boolean")
            out["defer_loading"] = value
        callers = tool.get("allowed_callers")
        if callers is None:
            callers = fn.get("allowed_callers")
        if callers is not None:
            if not isinstance(callers, list) or not all(isinstance(c, str) for c in callers):
                raise _bad_tool("allowed_callers must be a list of strings")
            out["allowed_callers"] = callers
    if out_type == "custom":
        examples = tool.get("input_examples")
        if not isinstance(examples, list):
            examples = fn.get("input_examples")
        if isinstance(examples, list):
            out["input_examples"] = examples
    return out


OPENAI_TOOL_SEARCH_TOOL = {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}
TOOL_SEARCH_MODEL_INFO_REMEDY = (
    " If this model does run tool search, set `supports_tool_search: true` in its `model_info`, or for the SDK "
    "with `litellm.register_model`."
)


def _with_openai_tool_search_mapped(model: str, tools: list) -> list:
    """``_tools_with_openai_tool_search_mapped``: OpenAI's server-executed
    ``tool_search`` tool becomes Anthropic's regex tool search (one, at the first
    one's place) on a model that runs tool search; a native Anthropic search tool
    wins over it; anything else is refused (litellm drops it only under
    ``drop_params``, D6)."""
    def is_openai_search(t):
        return isinstance(t, dict) and t.get("type") == "tool_search"

    first = next((i for i, t in enumerate(tools) if is_openai_search(t)), None)
    if first is None:
        return tools
    if any(isinstance(t, dict) and t.get("type") in _TOOL_SEARCH_TYPES for t in tools):
        return [t for t in tools if not is_openai_search(t)]
    model_runs = _supports(model, "supports_tool_search")
    on_server = all(t.get("execution") in (None, "server") for t in tools if is_openai_search(t))
    if not (model_runs and on_server):
        raise _unsupported(
            f"{model} on {PROVIDER} cannot run the OpenAI `tool_search` tool as sent. Only a server-executed "
            f"`tool_search` on a route that supports tool search becomes Anthropic's tool search."
            f"{'' if model_runs else TOOL_SEARCH_MODEL_INFO_REMEDY} "
            "To drop it and the `defer_loading` of the other tools, set `litellm.drop_params=True` or for "
            "proxy:\n\n`litellm_settings:\n drop_params: true`\n",
            model,
        )
    return [*tools[:first], dict(OPENAI_TOOL_SEARCH_TOOL), *(t for t in tools[first + 1 :] if not is_openai_search(t))]


def _map_tool_or_server(tool: dict, tools: list, mcp_servers: list) -> None:
    mapped = _map_tool(tool)
    (mcp_servers if mapped.get("type") in ("url", "mcp") else tools).append(mapped)


def _map_tools(raw_tools) -> tuple[list, list]:
    """``AnthropicConfig._map_tools``: ``(tools, mcp_servers)``. A ``namespace``
    container is dropped and its nested tools mapped one by one; a tool
    already in Anthropic shape (``input_schema``) passes through."""
    tools: list = []
    mcp_servers: list = []
    for tool in raw_tools:
        if tool.get("type") == "namespace":
            for nested in tool.get("tools") or []:
                if "input_schema" in nested:
                    tools.append(nested)
                elif "function" not in nested and "name" in nested:
                    wrapped = {"type": nested.get("type", "function"), "function": {k: v for k, v in nested.items() if k != "type"}}
                    _map_tool_or_server(wrapped, tools, mcp_servers)
                elif "function" in nested:
                    _map_tool_or_server(nested, tools, mcp_servers)
        elif "input_schema" in tool:
            tools.append(tool)
        else:
            _map_tool_or_server(tool, tools, mcp_servers)
    return tools, mcp_servers


def _tool_betas(tools) -> list:
    """The ``anthropic-beta`` values the request's tools need
    (``get_anthropic_headers`` and ``update_headers_with_optional_anthropic_beta``)."""
    betas = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        kind = tool.get("type") or ""
        if kind.startswith("computer_") and kind in COMPUTER_TOOL_BETAS:
            betas.append(COMPUTER_TOOL_BETAS[kind])
        if kind in _TOOL_SEARCH_TYPES:
            betas.append(TOOL_SEARCH_BETA)
        callers = tool.get("allowed_callers")
        if isinstance(callers, list) and "code_execution_20250825" in callers:
            betas.append(TOOL_SEARCH_BETA)
        examples = tool.get("input_examples")
        if isinstance(examples, list) and examples:
            betas.append(TOOL_SEARCH_BETA)
        if kind == "code_execution_20250825":
            betas.append("code-execution-2025-08-25")
        if kind.startswith("web_fetch"):
            betas.append("web-fetch-2025-09-10")
        elif kind.startswith("memory"):
            betas.append("context-management-2025-06-27")
        if kind == ADVISOR_TOOL_TYPE:
            betas.append("advisor-tool-2026-03-01")
    return betas


def _map_stop(stop):
    if isinstance(stop, str):
        return [stop]
    if isinstance(stop, list) and stop:
        return list(stop)
    return None


def _map_reasoning_effort(effort, model):
    if effort == "none":
        if _thinks_by_default(model) and not _always_thinks(model):
            return {"type": "disabled"}
        return None
    if _is_adaptive(model):
        # Without display, Anthropic defaults adaptive thinking to display="omitted".
        return {"type": "adaptive", "display": "summarized"}
    budget = THINKING_BUDGETS.get(effort)
    if budget is None:
        raise exceptions.BadRequestError(
            message=f"Unmapped reasoning effort: {effort!r}. Must be one of: 'minimal', 'low', 'medium', "
            "'high', 'xhigh', 'max', 'none'.",
            llm_provider=PROVIDER,
            model=model,
        )
    return {"type": "enabled", "budget_tokens": budget}


def _map_web_search(options: dict) -> dict:
    tool = {"type": "web_search_20250305", "name": "web_search"}
    location = options.get("user_location")
    if location is not None:
        approx = location.get("approximate")
        if approx is not None:
            loc = {"type": "approximate"}
            for key in ("city", "region", "country", "timezone"):
                if key in approx:
                    loc[key] = approx[key]
            tool["user_location"] = loc
    size = options.get("search_context_size")
    if size is not None:
        tool["max_uses"] = WEB_SEARCH_MAX_USES[size]
    return tool


def _map_service_tier(value, model):
    tier = OPENAI_TO_ANTHROPIC_SERVICE_TIER.get(value)
    if tier is None:
        raise _unsupported(
            f"{model} does not support service_tier={value!r}. Anthropic accepts 'auto', 'standard_only', "
            f"or OpenAI's 'default' (sent as 'standard_only'). {DROP_UNSUPPORTED_PARAMS_HINT}",
            model,
        )
    return tier


# JSON schema helpers for output_format (json_schema_utils.py).
_SUB_KEYS = frozenset(
    (
        "additionalItems",
        "additionalProperties",
        "contains",
        "else",
        "if",
        "items",
        "not",
        "propertyNames",
        "then",
        "unevaluatedItems",
        "unevaluatedProperties",
    )
)
_SUB_LIST_KEYS = frozenset(("allOf", "anyOf", "items", "oneOf", "prefixItems"))
_SUB_MAP_KEYS = frozenset(("$defs", "definitions", "dependentSchemas", "patternProperties", "properties"))


def _schema_nodes(schema):
    frontier = [schema]
    while frontier:
        yield from frontier
        nxt = []
        for node in frontier:
            for key, value in node.items():
                if key in _SUB_MAP_KEYS and isinstance(value, dict):
                    nxt += [s for s in value.values() if isinstance(s, dict)]
                elif key in _SUB_LIST_KEYS and isinstance(value, list):
                    nxt += [s for s in value if isinstance(s, dict)]
                elif key in _SUB_KEYS and isinstance(value, dict):
                    nxt.append(value)
        frontier = nxt


def _is_object_schema(node) -> bool:
    t = node.get("type")
    return t == "object" or (isinstance(t, list) and "object" in t)


def _has_open_object(schema) -> bool:
    for node in _schema_nodes(schema):
        ap = node.get("additionalProperties")
        if ap is True or isinstance(ap, dict) or "patternProperties" in node:
            return True
        if _is_object_schema(node) and "properties" not in node and ap is not False:
            return True
    return False


_CONSTRAINT_LABELS = {
    "minItems": "minimum number of items: {}",
    "maxItems": "maximum number of items: {}",
    "uniqueItems": "all array items must be unique",
    "contains": "array must contain an item matching: {}",
    "minContains": "minimum number of matching items: {}",
    "maxContains": "maximum number of matching items: {}",
    "prefixItems": "leading items must match, in order: {}",
    "minimum": "minimum value: {}",
    "maximum": "maximum value: {}",
    "exclusiveMinimum": "exclusive minimum value: {}",
    "exclusiveMaximum": "exclusive maximum value: {}",
    "multipleOf": "must be a multiple of {}",
    "minLength": "minimum length: {}",
    "maxLength": "maximum length: {}",
    "minProperties": "minimum number of properties: {}",
    "maxProperties": "maximum number of properties: {}",
    "patternProperties": "properties whose names match each pattern must satisfy: {}",
    "propertyNames": "property names must satisfy: {}",
    "dependentRequired": "dependent required properties: {}",
    "dependentSchemas": "dependent schemas: {}",
    "unevaluatedProperties": "unevaluated properties must satisfy: {}",
    "if": "conditional (if): {}",
    "then": "conditional (then): {}",
    "else": "conditional (else): {}",
    "not": "must not match: {}",
}
_ENUM_TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
}


def _enum_conflicts(schema) -> bool:
    values, declared = schema.get("enum"), schema.get("type")
    if not isinstance(values, list) or declared is None:
        return False
    if isinstance(declared, list):
        return True
    check = _ENUM_TYPE_CHECKS.get(declared)
    return check is not None and not all(check(v) for v in values)


def _filter_output_schema(schema):
    """``AnthropicConfig.filter_anthropic_output_schema``: drop constraints the
    output grammar cannot enforce, noting them in the description."""
    import json

    if not isinstance(schema, dict):
        return schema
    min_items = schema.get("minItems")
    enforced_min = isinstance(min_items, int) and not isinstance(min_items, bool) and min_items in (0, 1)
    unsupported = set(_CONSTRAINT_LABELS) - ({"minItems"} if enforced_min else set())
    notes = []
    for field, label in _CONSTRAINT_LABELS.items():
        if field not in schema or field not in unsupported:
            continue
        value = schema[field]
        if isinstance(value, bool) and not value:
            continue
        notes.append(label.format(json.dumps(value) if isinstance(value, (dict, list)) else value))
    result = {}
    if notes:
        note = "Note: " + ", ".join(notes) + "."
        desc = schema.get("description")
        result["description"] = f"{desc} {note}" if desc else note
    drop_type = _enum_conflicts(schema)

    def sub(v):
        return _filter_output_schema(v) if isinstance(v, dict) else v

    for key, value in schema.items():
        if key in unsupported or (key == "type" and drop_type) or (key == "description" and "description" in result):
            continue
        if key in ("properties", "$defs", "definitions"):
            result[key] = {n: sub(s) for n, s in value.items()} if isinstance(value, dict) else value
        elif key == "items":
            result[key] = sub(value)
        elif key in ("anyOf", "oneOf") and isinstance(value, list):
            result["anyOf"] = result.get("anyOf", []) + [sub(b) for b in value]
        elif key == "allOf" and isinstance(value, list):
            result[key] = [sub(b) for b in value]
        elif key == "$ref" and isinstance(value, str):
            result[key] = f"#{value}" if value.startswith(("/$defs/", "/definitions/")) else value
        else:
            result[key] = value
    if _is_object_schema(result):
        result["additionalProperties"] = False
    return result


# prompt_templates/common_utils.py: DEFS_MAX_INLINED_BYTES
DEFS_MAX_INLINED_BYTES = 10_000_000


def _estimate_json_bytes(obj) -> int:
    total, stack = 0, [obj]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            total += 2
            for k, v in x.items():
                total += len(str(k)) + 4
                stack.append(v)
        elif isinstance(x, list):
            total += 2 + max(0, len(x) - 1)
            stack.extend(x)
        elif isinstance(x, str):
            total += len(x) + 2
        elif isinstance(x, bool):
            total += 4 if x else 5
        elif x is None:
            total += 4
        else:
            total += 24
    return total


def _local_defs(node: dict) -> dict:
    out = {}
    for key in ("$defs", "definitions"):
        if isinstance(node.get(key), dict):
            out.update(node[key])
    return out


def _defs_unpacked(json_schema: dict) -> dict:
    """``defs_unpacked``: inline every ``$ref`` into ``$defs``/``definitions``
    (circular refs left as they are), bounded by a byte budget."""
    import copy

    unpacked = copy.deepcopy(dict(json_schema))
    dollar_defs = unpacked.pop("$defs", None)
    definitions = unpacked.pop("definitions", None)
    defs = {**(definitions if isinstance(definitions, dict) else {}), **(dollar_defs if isinstance(dollar_defs, dict) else {})}
    if isinstance(dollar_defs, dict) and isinstance(definitions, dict):
        defs.update({f"#/definitions/{n}": definitions[n] for n in dollar_defs.keys() & definitions.keys() if dollar_defs[n] != definitions[n]})
    if defs:
        _inline_refs(unpacked, defs)
    return unpacked


def _inline_refs(unpacked: dict, defs: dict) -> None:
    """``unpack_defs``: expand, in place, every ``$ref`` whose last path
    segment names a definition in scope (circular refs left as they are),
    bounded by a byte budget."""
    import copy
    from collections import deque

    queue = deque([(unpacked, None, None, ({**defs, **_local_defs(unpacked)},), frozenset())])
    inlined = 0
    while queue:
        node, parent, key, scope, chain = queue.popleft()
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str):
                name = ref.split("/")[-1]
                found = next(((ref, d[ref]) if ref in d else (name, d[name]) for d in scope if name in d), None)
                if found is None or found[0] in chain:
                    continue
                target = found[1]
                if isinstance(target, bool):
                    target = {} if target else {"not": {}}
                elif not isinstance(target, dict):
                    raise ValueError(f"unpack_defs: a $ref target must be a schema object, not {type(target).__name__}")
                inlined += _estimate_json_bytes(target)
                if inlined > DEFS_MAX_INLINED_BYTES:
                    raise ValueError(
                        f"unpack_defs: inlined schema exceeded the {DEFS_MAX_INLINED_BYTES:,}-byte budget. Refusing to "
                        "deep-copy further to prevent schema-bomb resource exhaustion."
                    )
                local = _local_defs(target)
                child_scope = (local, *scope) if local else scope
                resolved = copy.deepcopy(target)
                if parent is not None:
                    parent[key] = resolved
                else:
                    unpacked.clear()
                    unpacked.update(resolved)
                    resolved = unpacked
                queue.append((resolved, parent, key, child_scope, chain | {found[0]}))
                continue
            local = _local_defs(node)
            child_scope = (local, *scope) if local else scope
            for k, v in node.items():
                queue.append((v, node, k, child_scope, chain))
        elif isinstance(node, list):
            for i, item in enumerate(node):
                queue.append((item, node, i, scope, chain))


def _output_format(value) -> dict | None:
    """``map_response_format_to_anthropic_output_format``."""
    if not isinstance(value, dict):
        return None
    schema = _response_format_schema(value)
    if schema is None:
        return None
    return {"type": "json_schema", "schema": _filter_output_schema(_defs_unpacked(schema))}


def _response_format_schema(value: dict):
    if "response_schema" in value:
        return value["response_schema"]
    if "json_schema" in value:
        return value["json_schema"]["schema"]
    return None


def _will_think(model: str, params: dict) -> bool:
    if _always_thinks(model):
        return True
    effort = params.get("reasoning_effort")
    if effort is not None and effort != "none":
        return True
    if effort == "none":
        return False
    return _thinks_by_default(model)


def _map_params(model: str, params: dict) -> dict:
    out: dict = {}
    tools = None
    if "tools" in params:
        tools, mcp_servers = _map_tools(_with_openai_tool_search_mapped(model, params["tools"]))
        out["tools"] = tools
        if mcp_servers:
            out["mcp_servers"] = mcp_servers
    for key in ("max_tokens", "max_completion_tokens"):
        if key in params:
            v = params[key]
            out["max_tokens"] = v if isinstance(v, int) else max(1, int(round(v)))
    if "tool_choice" in params:
        choice = _map_tool_choice(params["tool_choice"])
        if choice is not None:
            if choice["type"] in ("any", "tool") and _flag(model, "supports_forced_tool_use") is False:
                raise _unsupported(
                    f"{model} does not support forced tool use (tool_choice='required' or a named tool). "
                    "Use tool_choice='auto' and tell the model in the prompt when to call the tool, or set "
                    "`litellm.drop_params = True` to downgrade to 'auto' automatically.",
                    model,
                )
            out["tool_choice"] = choice
    if params.get("stream") is True:
        out["stream"] = True
    if "stop" in params:
        stop = _map_stop(params["stop"])
        if stop is not None:
            out["stop_sequences"] = stop
    for key in ("temperature", "top_p"):
        if key in params:
            value = params[key]
            if _supports_sampling(model) or (key == "temperature" and value == 1):
                out[key] = value
            else:
                hint = "Only temperature=1 is supported. " if key == "temperature" else ""
                raise _unsupported(f"{model} does not support {key}={value}. {hint}{DROP_UNSUPPORTED_PARAMS_HINT}", model)
    json_tool = False
    if isinstance(params.get("response_format"), dict):
        value = params["response_format"]
        schema = _response_format_schema(value)
        native = _supports(model, "supports_native_structured_output") and not (
            schema is not None
            and _has_open_object(schema)
            and params.get("reasoning_effort") is None
            and not params.get("tools")
            and _flag(model, "supports_forced_tool_use") is not False
        )
        if native:
            if schema is not None:
                out["output_format"] = _output_format(value)
        elif value.get("type") != "text" and schema is not None:
            forced = _flag(model, "supports_forced_tool_use") is not False and not _will_think(model, params)
            input_schema = {"type": "object"}
            input_schema.update(schema)
            tool = {"name": RESPONSE_FORMAT_TOOL_NAME, "input_schema": input_schema}
            if not forced:
                tool["description"] = RESPONSE_FORMAT_UNFORCED_TOOL_DESCRIPTION
            if forced:
                out["tool_choice"] = {"name": RESPONSE_FORMAT_TOOL_NAME, "type": "tool"}
            out["tools"] = [*out.get("tools", []), tool]
            json_tool = True
    if "reasoning_effort" in params:
        effort = params["reasoning_effort"]
        if isinstance(effort, dict):
            effort = effort.get("effort")
        if isinstance(effort, str):
            thinking = _map_reasoning_effort(effort, model)
            if thinking is None or thinking.get("type") == "disabled":
                out.pop("thinking", None)
                out.pop("output_config", None)
            if thinking is not None:
                out["thinking"] = thinking
                if thinking.get("type") != "disabled" and _is_adaptive(model):
                    mapped = REASONING_EFFORT_TO_OUTPUT_CONFIG_EFFORT.get(effort)
                    if mapped is None:
                        raise exceptions.BadRequestError(
                            message=f"Invalid reasoning_effort: {effort!r}. Must be one of: 'minimal', 'low', "
                            "'medium', 'high', 'xhigh', 'max', 'none'",
                            llm_provider=PROVIDER,
                            model=model,
                        )
                    out["output_config"] = {"effort": mapped}
    if isinstance(params.get("web_search_options"), dict):
        out["tools"] = [*out.get("tools", []), _map_web_search(params["web_search_options"])]
    if isinstance(params.get("service_tier"), str):
        out["service_tier"] = _map_service_tier(params["service_tier"], model)
    # update_optional_params_with_thinking_tokens: room for the thinking budget.
    thinking = out.get("thinking")
    thinking_on = (isinstance(thinking, dict) and thinking.get("type") == "enabled") or params.get(
        "reasoning_effort"
    ) is not None
    if thinking_on and "max_tokens" not in params and "max_completion_tokens" not in params:
        budget = thinking.get("budget_tokens") if isinstance(thinking, dict) else None
        if budget is not None:
            out["max_tokens"] = budget + DEFAULT_MAX_TOKENS
    return out, json_tool


# --- request: messages (anthropic_messages_pt) ---


def _tool_use_id(tool_use_id: str) -> str:
    return _TOOL_USE_ID_INVALID.sub("_", tool_use_id) or "tool_use_id"


def _cache(block: dict, original) -> dict:
    cc = original.get("cache_control") if isinstance(original, dict) else None
    if isinstance(cc, dict):
        block["cache_control"] = cc
    return block


def _data_url(url: str, fmt=None) -> dict:
    try:
        media_type, data = url.split("data:")[1].split(";base64,")
    except (IndexError, ValueError) as e:
        raise exceptions.BadRequestError(
            message='Image url not in expected format. Example Expected input - "image_url": '
            '"data:image/jpeg;base64,{base64_image}". Supported formats - '
            f"['image/jpeg', 'image/png', 'image/gif', 'image/webp']. Error: {e}",
            llm_provider=PROVIDER,
            model=None,
        ) from None
    return {"type": "base64", "media_type": fmt or media_type.replace("\\/", "/"), "data": data}


def _is_pdf(media_type) -> bool:
    return isinstance(media_type, str) and media_type.split(";")[0].strip().lower() == "application/pdf"


def _image_block(image_url, fmt=None) -> dict:
    if isinstance(image_url, dict):
        url = image_url.get("url") or ""
        fmt = fmt if fmt is not None else image_url.get("format")
    else:
        url = image_url or ""
    if url.startswith("https://"):
        source = {"type": "url", "url": url}
        return {"type": "document" if _is_pdf(fmt) else "image", "source": source}
    if url.startswith("http://"):
        # litellm downloads http:// images and inlines them; literllm sends no
        # request besides the provider call.
        raise exceptions.BadRequestError(
            message=f"literllm does not download http:// image URLs; pass a data URL or an https URL: {url}",
            llm_provider=PROVIDER,
            model=None,
        )
    source = _data_url(url, fmt)
    if _is_pdf(source["media_type"]):
        return {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": source["data"]}}
    return {"type": "image", "source": source}


def _file_block(part: dict) -> dict:
    sub = part.get("file")
    if sub is None:
        raise exceptions.BadRequestError(
            message="Content block has type='file' but is missing the required 'file' field",
            llm_provider=PROVIDER,
            model=None,
        )
    file_data, file_id, fmt = sub.get("file_data"), sub.get("file_id"), sub.get("format")
    if file_data:
        return {"type": "document", "source": _data_url(file_data, fmt)}
    if file_id:
        if fmt:
            if fmt in ("application/pdf", "text/plain"):
                return {"type": "document", "source": {"type": "file", "file_id": file_id}}
            if fmt in ("image/jpeg", "image/png", "image/gif", "image/webp"):
                return {"type": "image", "source": {"type": "file", "file_id": file_id}}
            return {"type": "container_upload", "file_id": file_id}
        if file_id.startswith("http"):
            return {"type": "document", "source": {"type": "url", "url": file_id}}
        return {"type": "container_upload", "file_id": file_id}
    raise exceptions.BadRequestError(
        message=f"Either file_data or file_id must be present in the file message: {part}",
        llm_provider=PROVIDER,
        model=None,
    )


def _user_blocks(content) -> list:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    blocks = []
    for part in content:
        # A non-object part fails on ``.get`` as in litellm; _convert_messages
        # turns that into the 400 litellm answers.
        kind = part.get("type", "")
        if kind == "image_url":
            blocks.append(_cache(_image_block(part["image_url"]), part))
        elif kind == "text":
            blocks.append(_cache({"type": "text", "text": part["text"]}, part))
        elif kind == "document":
            blocks.append(part)
        elif kind == "file":
            blocks.append(_cache(_file_block(part), part))
    return blocks


def _tool_result(msg: dict) -> dict:
    content = msg.get("content")
    if isinstance(content, list):
        out = []
        for part in content:
            kind = part.get("type")
            if kind == "text":
                block = {"type": "text", "text": part["text"]}
                if part.get("cache_control") is not None:
                    block["cache_control"] = part["cache_control"]
                out.append(block)
            elif kind == "image_url":
                iu = part["image_url"]
                url = iu.get("url") if isinstance(iu, dict) else iu
                if isinstance(url, str) and re.match(r"data:(application/pdf|text/plain)[;,]", url):
                    out.append(_cache(_file_block({"type": "file", "file": {"file_data": url}}), part))
                else:
                    out.append(_cache(_image_block(iu), part))
            elif kind == "file":
                out.append(_cache(_file_block(part), part))
        content = out
    elif not isinstance(content, str):
        content = ""
    if msg["role"] == "tool":
        tool_id = msg["tool_call_id"]
    else:
        import uuid

        tool_id = msg.get("tool_call_id") or str(uuid.uuid4())
    block = {"type": "tool_result", "tool_use_id": _tool_use_id(tool_id), "content": content}
    if msg.get("cache_control") is not None:
        block["cache_control"] = msg["cache_control"]
    return block


def _tool_inputs(arguments):
    import json

    if arguments is None or arguments == "":
        return {}
    if isinstance(arguments, dict):
        return arguments
    return json.loads(arguments)


ENCRYPTED_REASONING_SIGNATURE_PREFIX = "litellm_encrypted_reasoning:"


def _thinking_renders(block) -> bool:
    """A thinking block Anthropic accepts back: signed, not another provider's
    encrypted reasoning (reasoning_utils), and a redacted block with data."""
    if not isinstance(block, dict) or block.get("type") not in ("thinking", "redacted_thinking"):
        return False
    field = block.get("signature") if block["type"] == "thinking" else block.get("data")
    if isinstance(field, str) and field.startswith(ENCRYPTED_REASONING_SIGNATURE_PREFIX):
        return False
    if block["type"] == "thinking":
        return isinstance(field, str) and len(field) > 0
    return isinstance(field, str) and bool(field.strip())


def _replayable_thinking(blocks) -> list:
    """Signed blocks without stream-only keys. A block that is not an object
    stays as it is, so the translation probe in _convert_messages sees it."""
    from collections.abc import Mapping

    out = []
    for b in () if blocks is None else blocks:
        if isinstance(b, Mapping):
            b = dict(b)
        elif callable(getattr(b, "model_dump", None)):
            b = b.model_dump()
        else:
            out.append(b)
            continue
        if b.get("type") in ("thinking", "redacted_thinking") and not _thinking_renders(b):
            continue  # Anthropic verifies signatures; an unsigned block is rejected.
        out.append({k: v for k, v in b.items() if k != "index"})
    return out


# --- mid-conversation system messages (prompt_templates/mid_conversation_system.py) ---

# Sets, as in litellm: an unhashable role or part type fails with the
# TypeError _message_field_error reads.
_USER_TYPE_ROLES = frozenset(("user", "tool", "function"))
_TOOL_ROLES = frozenset(("tool", "function"))
_RENDERED_PART_TYPES = frozenset(("text", "image_url", "document", "file"))


def _system_text_parts(message) -> list:
    """The OpenAI text blocks of a system message's non-empty text."""
    content = message.get("content")
    if isinstance(content, str):
        if not content:
            return []
        block = {"type": "text", "text": content}
        cc = _ephemeral(message.get("cache_control"))
        return [{**block, "cache_control": cc} if cc else block]
    out = []
    for part in content if isinstance(content, list) else ():
        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str) and part["text"]:
            cc = _ephemeral(part.get("cache_control"))
            out.append({"type": "text", "text": part["text"], **({"cache_control": cc} if cc else {})})
    return out


def _ephemeral(value):
    """``_cache_control``: the client's marker in the only shape Anthropic accepts."""
    if not isinstance(value, dict) or value.get("type") != "ephemeral":
        return None
    ttl = value.get("ttl")
    return {"type": "ephemeral", "ttl": ttl} if ttl in ("1h", "5m") else {"type": "ephemeral"}


def _converted_user_turns(run) -> list:
    return [
        {"role": "user", "content": [{"type": "text", "text": CONVERTED_SYSTEM_NOTE}, *_system_text_parts(m)]}
        for m in run
        if _system_text_parts(m)
    ]


def _converted_for_unflagged_model(messages: list) -> list:
    """Every system message becomes a user turn in place; one caught among a
    tool call turn's results moves after the last of them."""
    import itertools

    out = []
    for in_segment, group in itertools.groupby(messages, key=lambda m: m.get("role") in ("system", *_TOOL_ROLES)):
        group = list(group)
        if in_segment:
            out += [m for m in group if m.get("role") != "system"]
            out += _converted_user_turns([m for m in group if m.get("role") == "system"])
        else:
            out += group
    return out


def _assistant_renders(message, answered) -> bool:
    content = message.get("content")
    if isinstance(content, str):
        return True
    for part in content if isinstance(content, list) else ():
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in ("thinking", "redacted_thinking"):
            if _thinking_renders(part):
                return True
        elif kind in ("text", "server_tool_use") or (isinstance(kind, str) and kind.endswith("_tool_result")):
            return True
    if any(_thinking_renders(b) for b in message.get("thinking_blocks") or ()):
        return True
    calls = message.get("tool_calls") or []
    fields = message.get("provider_specific_fields") if isinstance(message.get("provider_specific_fields"), dict) else {}
    search_ids = [
        tc.get("id")
        for tc in calls
        if isinstance(tc, dict)
        and _is_tool_search_use(tc.get("id"), (tc.get("function") or {}).get("name"))
        and not tool_call_is_rebuilt_as_server_tool_use(tc.get("id"), fields)
    ]
    if len(search_ids) < len(calls) or (search_ids and not answered.isdisjoint(search_ids)):
        return True
    return bool(message.get("function_call")) or bool(fields.get("compaction_blocks"))


def _renders(message, answered) -> bool:
    role = message.get("role")
    if role in _TOOL_ROLES:
        return True
    if role == "assistant":
        return _assistant_renders(message, answered)
    content = message.get("content")
    return (
        isinstance(content, str)
        or not content
        or any(isinstance(p, dict) and p.get("type") in _RENDERED_PART_TYPES for p in content)
    )


def _answered_by_index(messages: list) -> dict:
    out = {}
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        j = i + 1
        while j < len(messages) and messages[j].get("role") == "assistant":
            j += 1
        ids = set()
        while j < len(messages) and messages[j].get("role") in _TOOL_ROLES:
            if isinstance(messages[j].get("tool_call_id"), str) and messages[j]["tool_call_id"]:
                ids.add(messages[j]["tool_call_id"])
            j += 1
        out[i] = frozenset(ids)
    return out


def _placed_for_flagged_model(messages: list) -> list:
    """Keep system messages as ``role: "system"`` where Anthropic accepts them:
    after a user turn and before an assistant turn (or last). A run after an
    assistant turn moves behind the next user turn; a run with no valid slot
    becomes user turns in place. Runs on one slot merge."""
    import itertools

    indexed = [(i, m) for i, m in enumerate(messages) if m.get("role") != "system"]
    blocks = [
        (is_user, [i for i, _ in group])
        for is_user, group in itertools.groupby(indexed, key=lambda p: p[1].get("role") in _USER_TYPE_ROLES)
    ]
    block_of = {i: b for b, (_, idxs) in enumerate(blocks) for i in idxs}
    answered = _answered_by_index(messages)
    rendered = {i for i, m in enumerate(messages) if _renders(m, answered.get(i, frozenset()))}
    may_follow = [True] * (len(blocks) + 1)
    for b in range(len(blocks) - 1, -1, -1):
        is_user, idxs = blocks[b]
        may_follow[b] = may_follow[b + 1] if rendered.isdisjoint(idxs) else not is_user
    anchorable = [not rendered.isdisjoint(idxs) and may_follow[b + 1] for b, (_, idxs) in enumerate(blocks)]
    system_idx = [i for i, m in enumerate(messages) if m.get("role") == "system"]
    runs = [[i for _, i in g] for _, g in itertools.groupby(enumerate(system_idx), key=lambda p: p[1] - p[0])]
    anchored: dict = {}
    converted_after: dict = {}
    for run in runs:
        previous = run[0] - 1
        neighbour = previous if messages[previous].get("role") in _USER_TYPE_ROLES else run[-1] + 1
        anchor = None
        if neighbour < len(messages) and messages[neighbour].get("role") in _USER_TYPE_ROLES:
            b = block_of[neighbour]
            anchor = b if anchorable[b] else None
        if anchor is None:
            converted_after[previous] = run
        else:
            anchored.setdefault(anchor, []).extend(run)
    out = []
    for b, (is_user, idxs) in enumerate(blocks):
        for i in idxs:
            out.append(messages[i])
            out += _converted_user_turns([messages[j] for j in converted_after.get(i, ())])
        if is_user:
            parts = [p for j in anchored.get(b, ()) for p in _system_text_parts(messages[j])]
            if parts:
                out.append({"role": "system", "content": parts})
    return out


def _place_mid_conversation_system(model: str, messages: list) -> list:
    """``place_mid_conversation_system``, on the messages after the leading system run."""
    if not any(m.get("role") == "system" for m in messages):
        return messages
    if _supports(model, "supports_mid_conversation_system"):
        return _placed_for_flagged_model(messages)
    return _converted_for_unflagged_model(messages)


# types/llms/anthropic.py
TOOL_SEARCH_TOOL_NAMES = frozenset(("tool_search_tool_regex", "tool_search_tool_bm25"))


def _is_tool_search_use(tool_id, tool_name) -> bool:
    return isinstance(tool_id, str) and tool_id.startswith("srvtoolu_") and tool_name in TOOL_SEARCH_TOOL_NAMES


def _is_empty_text_block(block) -> bool:
    if not isinstance(block, dict) or block.get("type") != "text":
        return False
    text = block.get("text")
    return not text.strip() if isinstance(text, str) else True


def _survives_assistant_conversion(block) -> bool:
    if not isinstance(block, dict):
        return False
    kind = block.get("type")
    if kind == "thinking":
        signature = block.get("signature")
        return isinstance(signature, str) and len(signature) > 0
    if kind == "redacted_thinking":
        data = block.get("data")
        return isinstance(data, str) and bool(data.strip())
    if kind == "server_tool_use":
        return True
    return isinstance(kind, str) and kind.endswith("_tool_result")


def _tool_call_survives(tc) -> bool:
    tc = tc if isinstance(tc, dict) else tc.model_dump()
    if tc.get("type") != "function":
        return False
    return not _is_tool_search_use(tc.get("id"), (tc.get("function") or {}).get("name"))


def _sanitize_empty_text(message: dict) -> dict:
    """``factory._sanitize_empty_text_content``: Anthropic rejects empty text, so
    it is dropped from an assistant turn that carries other content and replaced
    by the placeholder everywhere else."""
    if message.get("role") not in ("user", "assistant"):
        return message
    content = message.get("content")
    if message["role"] == "user" and not content:
        return {**message, "content": EMPTY_TEXT_PLACEHOLDER}  # an empty user turn still reaches the wire
    if isinstance(content, str):
        if content.strip():
            return message
    elif not (isinstance(content, list) and any(map(_is_empty_text_block, content))):
        return message
    drop = message.get("role") == "assistant" and (
        any(_tool_call_survives(tc) for tc in message.get("tool_calls") or [])
        or (isinstance(content, list) and any(map(_survives_assistant_conversion, content)))
    )
    if isinstance(content, str):
        return {**message, "content": None if drop else EMPTY_TEXT_PLACEHOLDER}
    if drop:
        return {**message, "content": [b for b in content if not _is_empty_text_block(b)]}
    return {
        **message,
        "content": [{**b, "text": EMPTY_TEXT_PLACEHOLDER} if _is_empty_text_block(b) else b for b in content],
    }


def _paused(tool_calls, fields: dict, answered: frozenset) -> bool:
    """``factory._paused_server_tool_use_ids``: a turn with a server tool call
    that has no result, and no client tool call, replays none of its separate
    thinking blocks."""
    server_ids = {tc.get("id") for tc in fields.get("server_tool_calls") or () if isinstance(tc, dict)}
    unrun = False
    for tc in tool_calls if isinstance(tool_calls, list) else ():
        if not isinstance(tc, dict) or tc.get("type", "function") != "function":
            continue
        tool_id = tc.get("id")
        if not isinstance(tool_id, str):
            continue
        name = (tc.get("function") or {}).get("name") if isinstance(tc.get("function"), dict) else None
        if tool_call_is_rebuilt_as_server_tool_use(tool_id, fields, answered):
            continue
        if tool_id not in answered and _is_tool_search_use(tool_id, name):
            continue
        if tool_id not in answered and (tool_id in server_ids or tool_id.startswith("srvtoolu_")):
            unrun = True
            continue
        return False  # a client tool_use
    return unrun


def _assistant_blocks(msg: dict, answered: frozenset = frozenset(), final: bool = False) -> list:
    blocks = []
    unrun = []
    content = msg.get("content")
    tool_calls = msg.get("tool_calls") or []
    psf = msg.get("provider_specific_fields")
    paused = _paused(tool_calls, psf if isinstance(psf, dict) else {}, answered) and msg.get("function_call") is None
    thinking_blocks = None if paused else msg.get("thinking_blocks")
    thinking = _replayable_thinking(thinking_blocks)
    if isinstance(content, list):
        separate = list(thinking_blocks or ())
        for part in _with_missing_thinking_blocks(content, separate):
            if not isinstance(part, dict):
                continue
            if not isinstance(part.get("type"), str) and any(part is b for b in separate):
                blocks.append(part)  # unreadable: the probe in _convert_messages names it
            elif part.get("type") in ("thinking", "redacted_thinking"):
                blocks += () if paused else _replayable_thinking([part])
            elif part.get("type") == "text" and part.get("text"):
                blocks.append(_cache({"type": "text", "text": part["text"]}, part))
            elif part.get("type") == "server_tool_use" or str(part.get("type", "")).endswith("_tool_result"):
                blocks.append(part)
    else:
        blocks += thinking
        if isinstance(content, str) and content:
            if not content.strip():
                if not tool_calls:
                    blocks.append(_cache({"type": "text", "text": EMPTY_TEXT_PLACEHOLDER}, msg))
            else:
                blocks.append(_cache({"type": "text", "text": content}, msg))
    # Server tool calls a response kept in provider_specific_fields replay first,
    # each followed by its kept result (factory.py convert_to_anthropic_tool_invoke).
    fields = msg.get("provider_specific_fields")
    fields = fields if isinstance(fields, dict) else {}
    tool_calls = [tc if isinstance(tc, dict) else tc.model_dump() for tc in tool_calls]
    client_ids = {tc.get("id") for tc in tool_calls}
    server_calls = [tc for tc in fields.get("server_tool_calls") or () if isinstance(tc, dict) and tc.get("id") not in client_ids]
    server_ids = {tc.get("id") for tc in server_calls}
    for tc in [*server_calls, *tool_calls]:
        if tc.get("type", "function") != "function":
            continue
        fn = tc.get("function") or {}
        tool_id = tc.get("id")
        inputs = _tool_inputs(fn.get("arguments"))
        if tool_call_is_rebuilt_as_server_tool_use(tool_id, fields, answered):
            blocks.append({"type": "server_tool_use", "id": tool_id, "name": fn.get("name"), "input": inputs})
            blocks.append(_kept_server_result(tool_id, fields))
            continue
        if _is_tool_search_use(tool_id, fn.get("name")) and tool_id not in answered:
            continue  # a tool search call whose result is not replayed is dropped
        # litellm reads the id as a string here; a non-string id fails with the
        # AttributeError _message_field_error blames on it.
        if (tool_id in server_ids or tool_id.startswith("srvtoolu_")) and tool_id not in answered:
            unrun.append({"type": "server_tool_use", "id": tool_id, "name": fn.get("name"), "input": inputs})
            blocks.append(unrun[-1])
            continue
        block = {"type": "tool_use", "id": _tool_use_id(tool_id), "name": fn.get("name"), "input": inputs}
        blocks.append(_cache(block, tc))
    fc = msg.get("function_call")
    if fc is not None:
        import uuid

        blocks.append(
            {"type": "tool_use", "id": str(uuid.uuid4()), "name": fc.get("name") or "", "input": _tool_inputs(fc.get("arguments"))}
        )
    # factory._paused_turn_replay: a paused turn's unrun server tool calls are
    # not replayed, except the last one on the final message.
    dropped = (unrun[:-1] if final else unrun) if paused else ()
    blocks = [b for b in blocks if not any(b is d for d in dropped)]
    seen, out = set(), []
    for b in blocks:
        key = b.get("id") if b.get("type") in ("tool_use", "server_tool_use") else None
        if key is not None:
            if key in seen:
                continue
            seen.add(key)
        out.append(b)
    return out


def _thinking_identity(item):
    if not isinstance(item, dict):
        return None
    kind = item.get("type")
    if kind == "redacted_thinking" and isinstance(item.get("data"), str):
        return ("redacted_thinking", item["data"])
    if kind == "thinking" and isinstance(item.get("signature"), str) and item["signature"]:
        return ("thinking", item["signature"])
    if kind in ("thinking", "redacted_thinking"):
        text, signed = item.get("thinking"), item.get("signature")
        if (text is None or isinstance(text, str)) and (signed is None or isinstance(signed, str)):
            return (kind, text, signed)
    return None


def _with_missing_thinking_blocks(content: list, thinking_blocks: list) -> list:
    """``factory._with_missing_thinking_blocks``: the message's separate
    ``thinking_blocks`` that the inline content does not already carry, placed
    around the inline blocks they sit between."""
    if not thinking_blocks:
        return content
    block_ids = [_thinking_identity(b) for b in thinking_blocks]
    positions = {}
    for index, identity in reversed(list(enumerate(map(_thinking_identity, content)))):
        if identity is not None:
            positions[identity] = index
    anchors = [i for i, identity in enumerate(block_ids) if identity in positions]
    if not anchors:
        return [*thinking_blocks, *content]
    before = {positions[block_ids[end]]: thinking_blocks[start + 1 : end] for start, end in zip((-1, *anchors), anchors)}
    after = {positions[block_ids[anchors[-1]]]: thinking_blocks[anchors[-1] + 1 :]}
    out = []
    for index, item in enumerate(content):
        out += before.get(index, ())
        out.append(item)
        out += after.get(index, ())
    return out


def _server_tool_answers_replaced_by_their_result(messages: list) -> frozenset:
    """``factory.server_tool_answers_replaced_by_their_result``: a caller's tool
    answer to a server call whose result the assistant turn kept is dropped, as
    long as something else still makes the following user turn."""
    replaced: set = set()
    for index, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        fields = m.get("provider_specific_fields") if isinstance(m.get("provider_specific_fields"), dict) else {}
        calls = [*(m.get("tool_calls") or ()), *(fields.get("server_tool_calls") or ())]
        kept = {
            tc.get("id")
            for tc in calls
            if isinstance(tc, dict) and tool_call_is_rebuilt_as_server_tool_use(tc.get("id"), fields)
        }
        if not kept:
            continue
        following = []
        for later in messages[index + 1 :]:
            if later.get("role") == "assistant":
                break
            following.append(later)
        if any(f.get("role") in _USER_TYPE_ROLES and f.get("tool_call_id") not in kept for f in following):
            replaced |= {f.get("tool_call_id") for f in following if isinstance(f.get("tool_call_id"), str)} & kept
    return frozenset(replaced)


def _kept_server_result(tool_id, fields: dict) -> dict:
    for key in ("web_search_results", "tool_results"):
        for r in fields.get(key) or ():
            if isinstance(r, dict) and r.get("tool_use_id") == tool_id:
                return r
    raise AssertionError("tool_call_is_rebuilt_as_server_tool_use found no result")


def _system_text_blocks(msg: dict) -> list:
    content = msg.get("content")
    if isinstance(content, str):
        if not content:
            return []
        block = {"type": "text", "text": content}
        if "cache_control" in msg:
            block["cache_control"] = msg["cache_control"]
        return [block]
    out = []
    for part in content or []:
        if part.get("type") == "text" and not part.get("text"):
            continue
        block = {"type": part.get("type"), "text": part.get("text")}
        if "cache_control" in part:
            block["cache_control"] = part["cache_control"]
        out.append(block)
    return out


# --- malformed message fields (chat/transformation.py non_string_message_field_error,
# malformed_thinking_blocks_error, translated_without_malformed_thinking_blocks) ---


def _message_field(message, key):
    get = getattr(message, "get", None)
    return get(key) if callable(get) else getattr(message, key, None)


def _with_message_field(message, key, value):
    base = message if isinstance(message, dict) else message.model_dump()
    return {**base, key: value}


def _parts_of(value) -> tuple:
    from collections.abc import Sequence

    return tuple(value) if isinstance(value, Sequence) and not isinstance(value, str) else ()


def _invalid_type(field_path: str, value, expected: str = "a string") -> exceptions.BadRequestError:
    return exceptions.BadRequestError(
        message=f"Invalid type for '{field_path}': expected {expected}, got {type(value).__name__}",
        llm_provider=PROVIDER,
        model=None,
    )


def _is_present_non_string(value) -> bool:
    return value is not None and not isinstance(value, str)


def _is_unhashable_value_behind(error: TypeError, value) -> bool:
    from collections.abc import Hashable

    return not isinstance(value, Hashable) and f"unhashable type: '{type(value).__name__}'" in str(error)


def _roles_failing(messages, fails):
    roles = ((i, _message_field(m, "role")) for i, m in enumerate(messages))
    return ((f"messages[{i}].role", role) for i, role in roles if fails(role))


def _assistant_tool_call_ids_failing(messages, fails):
    for i, m in enumerate(messages):
        if _message_field(m, "role") != "assistant":
            continue
        for position, tc in enumerate(_parts_of(_message_field(m, "tool_calls"))):
            tool_id = _message_field(tc, "id")
            if fails(tool_id):
                yield f"messages[{i}].tool_calls[{position}].id", tool_id


def _tool_answer_ids_failing(messages, fails):
    for i, m in enumerate(messages):
        if _message_field(m, "role") in ("tool", "function"):
            tool_id = _message_field(m, "tool_call_id")
            if fails(tool_id):
                yield f"messages[{i}].tool_call_id", tool_id


def _fields_behind(messages, error: Exception):
    import functools
    import itertools

    if isinstance(error, TypeError):
        caused = functools.partial(_is_unhashable_value_behind, error)
        return itertools.chain(
            _assistant_tool_call_ids_failing(messages, caused),
            _tool_answer_ids_failing(messages, caused),
            _roles_failing(messages, caused),
        )
    if isinstance(error, AttributeError):
        return _assistant_tool_call_ids_failing(
            messages, lambda value: _is_present_non_string(value) and value is error.obj
        )
    return ()


def _message_field_error(messages, error: Exception):
    """The 400 naming a non-string role (any failure) or the role or tool call
    id the failure came from; ``None`` when no field explains it."""
    import itertools

    found = next(
        itertools.chain(
            _roles_failing(messages, lambda value: bool(value) and _is_present_non_string(value)),
            _fields_behind(messages, error),
        ),
        None,
    )
    return None if found is None else _invalid_type(*found)


def _is_non_list_thinking_blocks(value) -> bool:
    from collections.abc import Mapping, Set

    return isinstance(value, (int, float)) or (isinstance(value, (str, bytes, bytearray, Set, Mapping)) and bool(value))


def _thinking_block_fault(field: str, block):
    from collections.abc import Mapping

    if not isinstance(block, Mapping):
        return field, block, "an object"
    if isinstance(block.get("type"), str):
        return None
    return f"{field}.type", block.get("type"), "a string"


def _thinking_blocks_faults(index: int, thinking_blocks) -> list:
    if _is_non_list_thinking_blocks(thinking_blocks):
        return [(f"messages[{index}].thinking_blocks", thinking_blocks, "a list")]
    faults = (
        _thinking_block_fault(f"messages[{index}].thinking_blocks[{position}]", block)
        for position, block in enumerate(_parts_of(thinking_blocks))
    )
    return [fault for fault in faults if fault is not None]


def _malformed_thinking_blocks_error(messages):
    for i, m in enumerate(messages):
        if _message_field(m, "role") == "assistant":
            faults = _thinking_blocks_faults(i, _message_field(m, "thinking_blocks"))
            if faults:
                return _invalid_type(*faults[0])
    return None


def _without_malformed_thinking_blocks(message):
    thinking_blocks = _message_field(message, "thinking_blocks")
    if not _thinking_blocks_faults(0, thinking_blocks):
        return message
    if _is_non_list_thinking_blocks(thinking_blocks):
        return _with_message_field(message, "thinking_blocks", None)
    kept = tuple(b for b in _parts_of(thinking_blocks) if _thinking_block_fault("", b) is None)
    return _with_message_field(message, "thinking_blocks", kept)


def _with_repeatable_thinking_blocks(message):
    """An assistant turn's thinking blocks given as a one-shot iterable
    (generator, ``dict.values()``, array-like) read once into a tuple, so every
    pass below sees the same blocks."""
    from collections.abc import Iterable, Mapping, Sequence, Set

    if _message_field(message, "role") != "assistant":
        return message
    blocks = _message_field(message, "thinking_blocks")
    if not isinstance(blocks, Iterable) or isinstance(blocks, (Sequence, Mapping, Set)):
        return message
    return _with_message_field(message, "thinking_blocks", tuple(blocks))


def _is_unreadable_block(block) -> bool:
    if not isinstance(block, dict):
        return not callable(getattr(block, "get", None))
    return not isinstance(block.get("type"), str)


def _translates_cleanly(model: str, placed: list) -> bool:
    try:
        turns = _translated_turns(model, placed)
    except Exception:  # noqa: BLE001  any failure means this probe failed, as in litellm
        return False
    return not any(_is_unreadable_block(b) for t in turns for b in _parts_of(t.get("content")))


def _translated_without_malformed_thinking_blocks(model: str, placed: list, messages: list) -> list:
    """Malformed ``thinking_blocks`` answer a 400 naming them only when they
    are what breaks the translation (litellm takes no ``drop_params`` here: D6)."""
    error = _malformed_thinking_blocks_error(messages)
    if error is None or _translates_cleanly(model, placed):
        return _translated_turns(model, placed)
    cleaned = [_without_malformed_thinking_blocks(m) for m in placed]
    if not _translates_cleanly(model, cleaned):
        return _translated_turns(model, placed)
    error.model = model
    raise error


def _convert_messages(model: str, messages: list) -> tuple[list, list]:
    """``(system_blocks, anthropic_messages)``: the leading system run becomes
    the top-level system prompt; the rest alternates user/assistant turns."""
    messages = [_with_repeatable_thinking_blocks(m) for m in messages]
    lead = 0
    while lead < len(messages) and messages[lead].get("role") == "system":
        lead += 1
    system = [b for m in messages[:lead] for b in _system_text_blocks(m)]
    try:
        placed = _place_mid_conversation_system(model, messages[lead:])
    except TypeError as error:
        field_error = _message_field_error(messages, error)
        if field_error is None:
            raise
        field_error.model = model
        raise field_error from error
    if not placed:
        raise exceptions.BadRequestError(
            message="Anthropic requires at least one non-system message. Either provide one, or set "
            "`litellm.modify_params = True` // `litellm_settings::modify_params: True` to add the dummy user message.",
            llm_provider=PROVIDER,
            model=model,
        )
    try:
        return system, _translated_without_malformed_thinking_blocks(model, placed, messages)
    except Exception as error:
        field_error = _message_field_error(messages, error)
        if field_error is not None:
            field_error.model = model
            raise field_error from error
        if isinstance(error, exceptions.APIError):
            raise
        raise exceptions.BadRequestError(
            message=f"{error}\nReceived Messages={messages}", llm_provider=PROVIDER, model=model
        ) from error


def _translated_turns(model: str, placed: list) -> list:
    """``anthropic_messages_pt`` on the messages after the leading system run."""
    rest = [_sanitize_empty_text(m) for m in placed]
    replaced = _server_tool_answers_replaced_by_their_result(rest)
    answered = frozenset(m.get("tool_call_id") for m in rest if m.get("role") == "tool") - replaced
    out = []
    i = 0
    while i < len(rest):
        start = i
        user = []
        while i < len(rest) and rest[i]["role"] in _USER_TYPE_ROLES:
            m = rest[i]
            if m["role"] == "user":
                if m.get("content"):
                    user += _user_blocks(m["content"])
            elif m.get("tool_call_id") not in replaced:
                user.append(_tool_result(m))
            i += 1
        if user:
            out.append({"role": "user", "content": user})
        assistant = []
        while i < len(rest) and rest[i]["role"] == "assistant":
            assistant += _assistant_blocks(rest[i], answered, final=i == len(rest) - 1)
            i += 1
        if assistant:
            out.append({"role": "assistant", "content": assistant})
        while i < len(rest) and rest[i]["role"] == "system":
            # _place_mid_conversation_system already put it after a user turn.
            blocks = _system_text_blocks(rest[i])
            if blocks:
                out.append({"role": "system", "content": blocks})
            i += 1
        if i == start:
            raise exceptions.BadRequestError(
                message=f"Invalid Message passed in {rest[i]}", llm_provider=PROVIDER, model=model
            )
    if out and out[-1]["role"] == "assistant":
        for block in out[-1]["content"]:
            if isinstance(block, dict) and block.get("type") == "text":
                block["text"] = block["text"].rstrip()
    return out


def _has_tool_blocks(messages: list) -> bool:
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            return True
        if m.get("role") in ("tool", "function"):
            return True
    return False


# litellm's add_dummy_tool, mapped to the Anthropic tool shape.
_DUMMY_TOOL = {
    "name": "dummy_tool",
    "input_schema": {"type": "object", "properties": {}},
    "type": "custom",
    "description": "This is a dummy tool call",
}


def _url(api_base: str) -> str:
    base = api_base.rstrip("/")
    if base.endswith("/v1/messages"):
        return base
    return f"{base}/v1/messages"


# The "anthropic" column of litellm/anthropic_beta_headers_config.json: the
# betas litellm forwards to the Anthropic API (every other value is dropped).
_SUPPORTED_BETAS = frozenset(
    (
        "advanced-tool-use-2025-11-20",
        "advisor-tool-2026-03-01",
        "afk-mode-2026-01-31",
        "analytics-usage-cost-2026-08-24",
        "cache-diagnosis-2026-04-07",
        "ce-plugins-2026-09-01",
        "ce-user-management-2026-07-13",
        "claude-code-20250219",
        "code-execution-2025-05-22",
        "code-execution-2025-08-25",
        "compact-2026-01-12",
        "compact-2026-09-04",
        "computer-use-2024-10-22",
        "computer-use-2025-01-24",
        "computer-use-2025-11-24",
        "context-1m-2025-08-07",
        "context-management-2025-06-27",
        "dangerous-tool-use-2026-09-03",
        "dreaming-2026-04-21",
        "effort-2025-11-24",
        "experimental-claude-tag-2026-10-21",
        "extended-cache-ttl-2025-04-11",
        "fallback-credit-2026-06-01",
        "fallback-credit-2026-07-01",
        "fast-mode-2026-02-01",
        "files-api-2025-04-14",
        "fine-grained-tool-streaming-2025-05-14",
        "inline-tools-2026-09-15",
        "interleaved-thinking-2025-05-14",
        "managed-agents-2026-04-01",
        "mcp-client-2025-04-04",
        "mcp-client-2025-11-20",
        "mcp-client-2026-09-15",
        "mcp-tunnels-2026-06-22",
        "message-batches-2024-09-24",
        "message-threads-2026-08-12",
        "mid-conversation-output-config-2026-07-01",
        "mid-conversation-system-clear-at-2026-08-21",
        "mid-conversation-tool-changes-2026-07-01",
        "model-context-window-exceeded-2025-08-26",
        "oauth-2025-04-20",
        "output-128k-2025-02-19",
        "output-300k-2026-03-24",
        "pdfs-2024-09-25",
        "per-turn-control-2026-07-01",
        "prompt-caching-2024-07-31",
        "prompt-caching-scope-2026-01-05",
        "redact-thinking-2026-02-12",
        "server-side-fallback-2026-06-01",
        "server-side-fallback-2026-07-01",
        "skills-2025-10-02",
        "spend-limit-reads-2026-09-26",
        "structured-outputs-2025-11-13",
        "structured-outputs-2025-12-15",
        "task-budgets-2026-03-13",
        "telemetry-destinations-2026-08-11",
        "thinking-binding-controls-2026-08-01",
        "thinking-display-updates-2026-08-18",
        "thinking-token-count-2026-05-13",
        "token-counting-2024-11-01",
        "token-efficient-tools-2025-02-19",
        "tool-examples-2025-10-29",
        "tool-search-tool-2025-10-19",
        "user-profiles-2026-03-24",
        "user-profiles-2026-08-18",
        "user-profiles-2026-09-04",
        "web-fetch-2025-09-10",
        "web-search-2025-03-05",
        "webhooks-2026-10-07",
    )
)


def _betas(headers: dict, add: list) -> None:
    """Merge the caller's ``anthropic-beta`` values with the ones the request
    needs, then keep only the betas litellm forwards (sorted, comma-joined, as
    ``anthropic_beta_headers_manager.update_headers_with_filtered_beta``)."""
    values = [b.strip() for k, v in headers.items() if k.lower() == "anthropic-beta" for b in v.split(",") if b.strip()]
    for k in [k for k in headers if k.lower() == "anthropic-beta"]:
        headers.pop(k)
    kept = sorted({b for b in [*values, *add] if b in _SUPPORTED_BETAS})
    if kept:
        headers["anthropic-beta"] = ",".join(kept)


def _validate_output_config(model: str, output_config) -> None:
    """``AnthropicConfig._apply_output_config``: reject an effort the model lacks."""
    if not isinstance(output_config, dict):
        return
    effort = output_config.get("effort")
    if effort is not None and effort not in ("high", "medium", "low", "xhigh", "max"):
        message = f"Invalid effort value: {effort!r}. Must be one of: 'high', 'medium', 'low', 'xhigh', 'max'"
    elif effort == "max" and not (_is_adaptive(model) or _supports(model, "supports_max_reasoning_effort")):
        message = f"effort='max' is not supported by this model. Got model: {model}"
    elif effort == "xhigh" and not _supports(model, "supports_xhigh_reasoning_effort"):
        message = f"effort='xhigh' is not supported by this model. Got model: {model}"
    else:
        return
    raise exceptions.BadRequestError(message=message, llm_provider=PROVIDER, model=model)


_EMAIL = re.compile(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")
_PHONE = re.compile(r"^\+?[\d\s\(\)-]{7,}$")


def _valid_user_id(user_id) -> bool:
    """Anthropic rejects emails and phone numbers as ``metadata.user_id``."""
    return isinstance(user_id, str) and not _EMAIL.match(user_id) and not _PHONE.match(user_id)


# --- tool names: Anthropic accepts ^[a-zA-Z0-9_-]{1,128}$ (transformation.py) ---

_TOOL_NAME_INVALID = re.compile(r"[^a-zA-Z0-9_-]")
_TOOL_NAME_MAX_LEN = 128


def _basic_sanitize_tool_name(name):
    """Lossy candidate: invalid characters become ``_``, cut to 128."""
    if not isinstance(name, str) or not name:
        return name
    return _TOOL_NAME_INVALID.sub("_", name)[:_TOOL_NAME_MAX_LEN]


def build_tool_name_maps(original_names) -> tuple[dict, dict]:
    """``(forward, reverse)`` for one request. Only rewritten names appear;
    already-valid names keep their slot, later collisions get ``_2``, ``_3``."""
    forward: dict = {}
    used: set = set()
    for original in original_names:
        if isinstance(original, str) and original and _basic_sanitize_tool_name(original) == original:
            used.add(original)
    for original in original_names:
        if not isinstance(original, str) or not original:
            continue
        candidate = _basic_sanitize_tool_name(original)
        if candidate == original or original in forward:
            continue
        unique, n = candidate, 1
        while unique in used:
            n += 1
            suffix = f"_{n}"
            unique = candidate[: _TOOL_NAME_MAX_LEN - len(suffix)] + suffix
        forward[original] = unique
        used.add(unique)
    return forward, {v: k for k, v in forward.items()}


def _sanitize_tool_names_in_request(body_params: dict) -> tuple[dict, dict]:
    """Rename ``custom`` tools (and a named ``tool_choice``) in place, copying
    each changed entry so the caller's dicts stay untouched. Hosted tools keep
    their reserved names."""
    tools = body_params.get("tools")
    if not isinstance(tools, list) or not tools:
        return {}, {}
    names = [t["name"] for t in tools if isinstance(t, dict) and t.get("type") == "custom" and isinstance(t.get("name"), str) and t["name"]]
    if not names:
        return {}, {}
    forward, reverse = build_tool_name_maps(names)
    if not forward:
        return forward, reverse
    body_params["tools"] = [
        {**t, "name": forward[t["name"]]}
        if isinstance(t, dict) and t.get("type") == "custom" and t.get("name") in forward
        else t
        for t in tools
    ]
    choice = body_params.get("tool_choice")
    if isinstance(choice, dict) and choice.get("type") == "tool" and choice.get("name") in forward:
        body_params["tool_choice"] = {**choice, "name": forward[choice["name"]]}
    return forward, reverse


def _rewrite_tool_names_in_messages(messages: list, forward: dict) -> list:
    """A copy of ``messages`` with assistant tool_call / function_call names
    renamed; untouched messages are shared, not copied."""
    if not forward:
        return messages
    out = []
    for msg in messages:
        if not isinstance(msg, dict) or not (msg.get("tool_calls") or msg.get("function_call")):
            out.append(msg)
            continue
        new = dict(msg)
        calls = msg.get("tool_calls")
        if isinstance(calls, list):
            new_calls = []
            for tc in calls:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"] in forward:
                    tc = {**tc, "function": {**fn, "name": forward[fn["name"]]}}
                new_calls.append(tc)
            new["tool_calls"] = new_calls
        fc = msg.get("function_call")
        if isinstance(fc, dict) and isinstance(fc.get("name"), str) and fc["name"] in forward:
            new["function_call"] = {**fc, "name": forward[fc["name"]]}
        out.append(new)
    return out


def tool_name_reverse_map(model: str, params: dict) -> dict:
    """The sanitized-to-original map ``chat_request`` used for these params;
    responses and streams use it to give callers back their own tool names."""
    if not params.get("tools"):
        return {}
    return _sanitize_tool_names_in_request({"tools": _map_tools(params["tools"])[0]})[1]


def add_code_execution_tool(messages: list, tools: list) -> list:
    """``AnthropicConfig.add_code_execution_tool``: a ``container_upload`` block
    needs the code execution tool, added unless one is already sent."""
    uploads = any(
        isinstance(part, dict) and part.get("type") == "container_upload"
        for m in messages
        if isinstance(m.get("content"), list)
        for part in m["content"]
    )
    if uploads and not any(str(t.get("type") or "").startswith("code_execution") for t in tools):
        tools.append({"name": "code_execution", "type": "code_execution_20250522"})
    return tools


def chat_request(model, messages, params, *, api_key, api_base, stream) -> Request:
    body_params, _ = _map_params(model, params)
    forward, _ = _sanitize_tool_names_in_request(body_params)
    messages = _rewrite_tool_names_in_messages(messages, forward)
    if "tools" not in body_params and _has_tool_blocks(messages):
        body_params["tools"] = [dict(_DUMMY_TOOL)]
    system, wire_messages = _convert_messages(model, messages)
    request_tools = body_params.get("tools") or []
    if not any(isinstance(t, dict) and t.get("type") == ADVISOR_TOOL_TYPE for t in request_tools):
        wire_messages = strip_advisor_blocks(wire_messages)
    wire_messages = list(without_stale_tool_search_results(wire_messages, request_tools))
    if body_params.get("tools"):
        # litellm only sends the added tool alongside tools the request already has.
        add_code_execution_tool(wire_messages, body_params["tools"])
    if system:
        body_params["system"] = system
    if "max_tokens" not in body_params:
        body_params["max_tokens"] = _max_output_tokens(model)
    _validate_output_config(model, body_params.get("output_config"))
    # litellm sends the caller's metadata["user_id"] (and nothing else) to Anthropic.
    metadata = params.get("metadata")
    if isinstance(metadata, dict) and _valid_user_id(metadata.get("user_id")):
        body_params["metadata"] = {"user_id": metadata["user_id"]}
    body = {"model": model, "messages": wire_messages, **body_params}
    headers = {
        "anthropic-version": ANTHROPIC_VERSION,
        "accept": "application/json",
        "content-type": "application/json",
        "x-api-key": api_key,
    }
    for k, v in (params.get("extra_headers") or {}).items():
        headers[k] = v
    if isinstance(api_key, AuthToken):
        headers.pop("x-api-key")
        headers.setdefault("authorization", f"Bearer {api_key}")
    oauth = _oauth_headers(headers, None if isinstance(api_key, AuthToken) else api_key)
    if headers.get("x-api-key") is None:
        headers.pop("x-api-key", None)
    _betas(
        headers,
        [
            *([STRUCTURED_OUTPUT_BETA] if body.get("output_format") is not None else []),
            *_tool_betas(body.get("tools")),
            *(["mcp-client-2025-04-04"] if body.get("mcp_servers") else []),
            *oauth,
        ],
    )
    return Request(method="POST", url=_url(api_base), headers=headers, json=body)


# --- replayed history the tools of this request no longer support (common_utils.py) ---

ADVISOR_TOOL_TYPE = "advisor_20260301"


def _advisor_use_id(block):
    if not isinstance(block, dict) or block.get("type") != "server_tool_use" or block.get("name") != "advisor":
        return None
    value = block.get("id")
    return value if isinstance(value, str) else None


def _advisor_result_id(block):
    if not isinstance(block, dict) or block.get("type") != "advisor_tool_result":
        return None
    value = block.get("tool_use_id")
    return value if isinstance(value, str) else None


def _advisor_result_text(block) -> str:
    raw = block.get("content") or ""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, dict) and raw.get("type") == "advisor_result":
        return raw.get("text") if isinstance(raw.get("text"), str) else ""
    parts = raw if isinstance(raw, (list, tuple)) else ()
    return next(
        ((p.get("text") if isinstance(p.get("text"), str) else "") for p in parts if isinstance(p, dict) and p.get("type") == "text"),
        "",
    )


def strip_advisor_blocks(messages: list, replace_with_text: bool = False) -> list:
    """``strip_advisor_blocks_from_messages`` (without ``drop_params``, D6): an
    advisor exchange in an assistant turn is removed, or replaced by its advice in
    an ``<advisor_feedback>`` text block; a block whose id is not a string is kept."""
    out = []
    for message in messages:
        content = message.get("content") if isinstance(message, dict) and message.get("role") == "assistant" else None
        if not isinstance(content, list):
            out.append(message)
            continue
        ids = frozenset(filter(None, map(_advisor_use_id, content)))
        if not ids:
            out.append(message)
            continue
        advice = {rid: _advisor_result_text(b) for b in content if (rid := _advisor_result_id(b)) in ids} if replace_with_text else {}
        kept = []
        for block in content:
            use_id = _advisor_use_id(block)
            if use_id in ids:
                text = advice.get(use_id, "")
                if text:
                    kept.append({"type": "text", "text": f"<advisor_feedback>\n{text}\n</advisor_feedback>"})
            elif _advisor_result_id(block) not in ids:
                kept.append(block)
        out.append({**message, "content": kept})
    return out


def _tool_search_result(block):
    """``(tool_use_id, tool_names)`` for a well-formed ``tool_search_tool_result``, else ``None``."""
    if not isinstance(block, dict) or block.get("type") != "tool_search_tool_result":
        return None
    tool_use_id, content = block.get("tool_use_id"), block.get("content")
    if not isinstance(tool_use_id, str) or not isinstance(content, dict):
        return None
    refs = content.get("tool_references")
    if not isinstance(refs, list) or not all(isinstance(r, dict) and isinstance(r.get("tool_name"), str) for r in refs):
        return None
    return tool_use_id, frozenset(r["tool_name"] for r in refs)


def without_stale_tool_search_results(messages, tools) -> tuple:
    """Leave out the tools a replayed tool search found that ``tools`` no longer
    holds, and the whole search when none are left (Anthropic rejects the reference)."""
    names = frozenset(n for t in tools if isinstance(t, dict) and isinstance(n := t.get("name"), str))
    blocks = (b for m in messages if m.get("role") == "assistant" and isinstance(m.get("content"), list) for b in m["content"])
    unloaded = [r for r in map(_tool_search_result, blocks) if r is not None and not names.issuperset(r[1])]
    if not unloaded:
        return tuple(messages)
    stale = frozenset(rid for rid, found in unloaded if names.isdisjoint(found))
    out = []
    for m in messages:
        content = m.get("content")
        if m.get("role") != "assistant" or not isinstance(content, list):
            out.append(m)
            continue
        kept = []
        for b in content:
            kind = b.get("type") if isinstance(b, dict) else None
            ref = b.get("id") if kind == "server_tool_use" else b.get("tool_use_id") if kind == "tool_search_tool_result" else None
            if isinstance(ref, str) and ref in stale:
                continue
            result = _tool_search_result(b)
            if result is not None and not names.issuperset(result[1]):
                refs = b["content"]["tool_references"]
                b = {**b, "content": {**b["content"], "tool_references": [r for r in refs if r["tool_name"] in names]}}
            kept.append(b)
        if kept == content:
            out.append(m)
        elif kept:
            out.append({**m, "content": kept})
    return tuple(out)


def tool_call_is_rebuilt_as_server_tool_use(tool_call_id, provider_specific_fields, answered_tool_ids=frozenset()) -> bool:
    """A server tool call is replayed as ``server_tool_use`` only when its result
    was kept in the message's ``provider_specific_fields``."""
    if (
        not isinstance(tool_call_id, str)
        or not tool_call_id.startswith("srvtoolu_")
        or tool_call_id in answered_tool_ids
        or not isinstance(provider_specific_fields, dict)
    ):
        return False
    for key in ("web_search_results", "tool_results"):
        results = provider_specific_fields.get(key)
        for r in results if isinstance(results, list) else ():
            if isinstance(r, dict) and r.get("tool_use_id") == tool_call_id:
                return True
    return False


OAUTH_TOKEN_PREFIX = "sk-ant-oat"
OAUTH_BETA = "oauth-2025-04-20"
AUTH_TOKEN_ENV = ("ANTHROPIC_AUTH_TOKEN",)


class AuthToken(str):
    """A credential from ``ANTHROPIC_AUTH_TOKEN``: sent as ``Authorization: Bearer``, not ``x-api-key``."""


def auth_header(api_key=None):
    """``AnthropicModelInfo.get_auth_header``: the credential header for a call,
    or ``None`` when there is no key and no auth token."""
    import os

    key = (api_key or "").strip() or os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key:
        if key.startswith(OAUTH_TOKEN_PREFIX):
            return {"authorization": f"Bearer {key}", "anthropic-beta": OAUTH_BETA}
        return {"x-api-key": key}
    token = os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip()
    return {"authorization": f"Bearer {token}"} if token else None


def is_oauth_key(value) -> bool:
    """``is_anthropic_oauth_key``: a Claude OAuth token, raw or ``Bearer``-prefixed."""
    if not value:
        return False
    return value.removeprefix("Bearer ").startswith(OAUTH_TOKEN_PREFIX)


def _oauth_headers(headers: dict, api_key) -> list:
    """``optionally_handle_anthropic_oauth``: an OAuth token (in an ``Authorization``
    header, else as the key) is sent as ``Bearer`` with the OAuth beta; returns the betas to add."""
    auth = next((v for k, v in headers.items() if k.lower() == "authorization"), "")
    if isinstance(auth, str) and auth.startswith(f"Bearer {OAUTH_TOKEN_PREFIX}"):
        for name in [k for k in headers if k.lower() in ("x-api-key", "authorization")]:
            headers.pop(name)
        headers["authorization"] = auth
    elif api_key and api_key.startswith(OAUTH_TOKEN_PREFIX):
        for name in [k for k in headers if k.lower() == "x-api-key"]:
            headers.pop(name)
        headers["authorization"] = f"Bearer {api_key}"
    else:
        return []
    headers["anthropic-dangerous-direct-browser-access"] = "true"
    return [OAUTH_BETA]


# --- response ---


def _cache_creation_details(iterations, cache_creation):
    """``AnthropicConfig._resolve_cache_creation_token_details``: the 5m/1h split
    of cache writes, summed over iterations when they carry it."""
    from ..types import LiteObject

    if iterations:
        breakdowns = [it["cache_creation"] for it in iterations if isinstance(it.get("cache_creation"), dict)]
        if breakdowns:
            five = sum(int(c.get("ephemeral_5m_input_tokens") or 0) for c in breakdowns)
            hour = sum(int(c.get("ephemeral_1h_input_tokens") or 0) for c in breakdowns)
            total = sum(int(it.get("cache_creation_input_tokens") or 0) for it in iterations)
            return LiteObject(ephemeral_5m_input_tokens=five + max(total - five - hour, 0), ephemeral_1h_input_tokens=hour)
    if not isinstance(cache_creation, dict):
        return None
    return LiteObject(
        ephemeral_5m_input_tokens=cache_creation.get("ephemeral_5m_input_tokens"),
        ephemeral_1h_input_tokens=cache_creation.get("ephemeral_1h_input_tokens"),
    )


def _usage(usage: dict, reasoning_content, payload=None) -> Usage:
    """``AnthropicConfig.calculate_usage``: cache reads and writes count toward
    ``prompt_tokens``; thinking tokens come from ``output_tokens_details``."""
    def num(v):
        return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0

    prompt = num(usage.get("input_tokens"))
    completion = num(usage.get("output_tokens"))
    iterations = usage.get("iterations")
    cache_write = cache_read = 0
    if iterations:
        prompt = sum(num(it.get("input_tokens")) for it in iterations)
        completion = sum(num(it.get("output_tokens")) for it in iterations)
        cache_write = sum(num(it.get("cache_creation_input_tokens")) for it in iterations)
        cache_read = sum(num(it.get("cache_read_input_tokens")) for it in iterations)
        prompt += cache_write + cache_read
    else:
        if usage.get("cache_creation_input_tokens") is not None:
            cache_write = usage["cache_creation_input_tokens"]
            prompt += cache_write
        if usage.get("cache_read_input_tokens") is not None:
            cache_read = usage["cache_read_input_tokens"]
            prompt += cache_read
    web_search = tool_search = None
    stu = usage.get("server_tool_use")
    if stu is not None:
        web_search = stu.get("web_search_requests")
        tool_search = stu.get("tool_search_requests")
    if tool_search is None and payload is not None:
        count = sum(
            1
            for c in payload.get("content", [])
            if c.get("type") == "server_tool_use" and "tool_search" in c.get("name", "")
        )
        if count:
            tool_search = count

    def thinking_tokens(u):
        details = u.get("output_tokens_details")
        if not isinstance(details, dict):
            return None
        t = details.get("thinking_tokens")
        return t if isinstance(t, int) and not isinstance(t, bool) else None

    reported = None
    if iterations:
        per = [thinking_tokens(it) if isinstance(it, dict) else None for it in iterations]
        if all(p is not None for p in per):
            reported = sum(per)
    if reported is None:
        reported = thinking_tokens(usage)
    if reported is not None:
        capped = min(max(0, reported), completion)
        ctd = {"reasoning_tokens": capped, "text_tokens": completion - capped}
    elif reasoning_content:
        # litellm estimates visible thinking with its tokenizer (tiktoken);
        # literllm carries no tokenizer, so the split is reported unknown.
        ctd = {"reasoning_tokens": None, "text_tokens": None}
    elif payload is not None and any(
        isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking") for b in payload.get("content") or []
    ):
        ctd = {"reasoning_tokens": None, "text_tokens": None}
    else:
        ctd = {"reasoning_tokens": 0, "text_tokens": completion}
    ptd = {
        "cached_tokens": cache_read,
        "cache_creation_tokens": cache_write,
        "text_tokens": prompt - cache_read - cache_write,
    }
    breakdown = _cache_creation_details(iterations, usage.get("cache_creation"))
    if breakdown is not None:
        ptd["cache_creation_token_details"] = breakdown
    server_tool_use = None
    if web_search is not None or tool_search is not None:
        server_tool_use = {"web_search_requests": web_search, "tool_search_requests": tool_search}
    return Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        prompt_tokens_details=ptd,
        completion_tokens_details=ctd,
        cache_creation_input_tokens=cache_write,
        cache_read_input_tokens=cache_read,
        server_tool_use=server_tool_use,
        iterations=iterations or None,
        # Billing modifiers as served (calculate_usage); literllm sends no speed.
        inference_geo=usage.get("inference_geo"),
        speed=usage.get("speed") if isinstance(usage.get("speed"), str) else None,
        service_tier=usage.get("service_tier"),
    )


def _finish_reason(stop_reason) -> str:
    return FINISH_REASONS.get(stop_reason, "stop")


def _json_mode(params: dict) -> bool:
    return isinstance(params.get("response_format"), dict)


def _json_tool_content(arguments_list, schema=None):
    """``AnthropicConfig.convert_tool_response_to_message``: the answer the
    JSON tool calls carry, as message content (``None`` without arguments)."""
    from . import _anthropic_envelope as envelope

    first = arguments_list[0] if arguments_list else None
    if first is None:
        return None
    if schema is not None:
        split = envelope.split_answer([a or "" for a in arguments_list], schema)
        if split is not None:
            return envelope.answer_json(split)
    obj = envelope.decoded_object(first)
    if obj is None:
        return first
    if schema is not None:
        return envelope.answer_json(envelope.unwrap_envelope(obj, schema, RESPONSE_FORMAT_TOOL_NAME))
    values = obj.get("values")
    return envelope.answer_json_text(obj if values is None else values, ensure_ascii=True)


def _resolve_json_mode(tool_calls: list, schema) -> tuple:
    """``_resolve_json_mode_non_streaming``: ``(replacement content,
    remaining tool calls, extra content)``. Only JSON tool calls: their answer
    replaces the message; mixed with the caller's tools: it is appended."""
    json_indices = [i for i, t in enumerate(tool_calls) if t["function"].get("name") == RESPONSE_FORMAT_TOOL_NAME]
    if not json_indices:
        return None, tool_calls, None
    if len(json_indices) == len(tool_calls):
        if tool_calls[json_indices[0]]["function"].get("arguments") is None:
            return None, tool_calls, None
        return _json_tool_content([t["function"].get("arguments") for t in tool_calls], schema), [], None
    extra = _json_tool_content([tool_calls[i]["function"].get("arguments") for i in json_indices], schema)
    return None, [t for i, t in enumerate(tool_calls) if i not in json_indices], extra


def _json_tool_schema(model: str, params: dict):
    """The schema of the JSON tool ``chat_request`` sent for these params."""
    try:
        tools = _map_params(model, params)[0].get("tools") or []
    except exceptions.APIError:
        return None
    tool = next((t for t in tools if isinstance(t, dict) and t.get("name") == RESPONSE_FORMAT_TOOL_NAME), None)
    from . import _anthropic_envelope as envelope

    return None if tool is None else envelope.schema_of(tool.get("input_schema"))


def _prefix_prompt(messages) -> str | None:
    """``get_prefix_prompt``: the text of a trailing assistant turn marked ``"prefix": True``,
    which litellm prepends to the reply's text."""
    if not messages:
        return None
    last = messages[-1]
    content = last.get("content")
    if last.get("role") == "assistant" and last.get("prefix", False) and isinstance(content, str):
        return content
    return None


def chat_response(model, payload, *, messages, params) -> ModelResponse:
    if "error" in payload:
        raise exceptions.APIError(message=str(payload["error"]), llm_provider=PROVIDER, model=model)
    reverse = tool_name_reverse_map(model, params)
    text, citations, thinking_blocks, reasoning, tool_calls, web_results, tool_results, compaction = (
        _extract_response_content(payload, reverse)
    )
    prefix = _prefix_prompt(messages)
    if prefix is not None and not (text or "").startswith(prefix):
        text = prefix + (text or "")
    server_ids = frozenset(
        b["id"] for b in payload.get("content") or [] if isinstance(b, dict) and b.get("type") == "server_tool_use" and isinstance(b.get("id"), str)
    )
    client_calls = [tc for tc in tool_calls if tc["id"] not in server_ids]
    fields = _provider_specific_fields(payload, citations, thinking_blocks, web_results, tool_results, compaction, tool_calls, server_ids)
    stop_reason = payload.get("stop_reason")
    replacement = extra = None
    if _json_mode(params):
        replacement, client_calls, extra = _resolve_json_mode(client_calls, _json_tool_schema(model, params))
    content = text or ""
    if extra:
        content = content + extra if content else extra
    refusal = _refusal_params(payload)
    message = {
        "role": "assistant",
        "content": content or None,
        "tool_calls": client_calls or None,
        "provider_specific_fields": fields,
        **refusal,
    }
    if thinking_blocks is not None:
        message["thinking_blocks"] = thinking_blocks
        message["reasoning_content"] = reasoning
    if replacement is not None:
        # The JSON tool's answer replaces the message; only the stop details
        # and input transformations stay on it.
        json_fields = dict(_stop_reason_fields(payload))
        if fields.get("input_transformations") is not None:
            json_fields["input_transformations"] = fields["input_transformations"]
        message = {"role": "assistant", "content": replacement, "provider_specific_fields": json_fields or None, **refusal}
        if thinking_blocks:
            message["thinking_blocks"] = thinking_blocks
            message["reasoning_content"] = reasoning
        stop_reason = "stop"
    response = ModelResponse(
        model=payload.get("model"),
        choices=[{"finish_reason": _finish_reason(stop_reason), "index": 0, "message": message}],
        usage=_usage(payload.get("usage") or {}, reasoning, payload),
    )
    response._hidden_params["provider_specific_fields"] = fields
    return response


def _extract_response_content(payload: dict, reverse: dict | None = None) -> tuple:
    """``AnthropicConfig.extract_response_content``: ``(text, citations,
    thinking_blocks, reasoning_content, tool_calls, web_search_results,
    tool_results, compaction_blocks)``."""
    import json

    text = ""
    citations = thinking_blocks = reasoning = web_results = tool_results = compaction = None
    tool_calls = []
    for idx, block in enumerate(payload.get("content") or []):
        kind = block.get("type")
        if kind == "text":
            text += block["text"]
        elif kind in ("tool_use", "server_tool_use"):
            name = block["name"]
            if kind == "tool_use" and reverse:
                name = reverse.get(name, name)
            call = {
                "id": block["id"],
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(block["input"])},
                "index": idx,
            }
            if "caller" in block:
                call["caller"] = block["caller"]
            tool_calls.append(call)
        elif isinstance(kind, str) and kind.endswith("_tool_result"):
            if kind in ("web_search_tool_result", "web_fetch_tool_result"):
                web_results = (web_results or []) + [block]
            else:
                tool_results = (tool_results or []) + [block]
        elif kind in ("thinking", "redacted_thinking"):
            thinking_blocks = (thinking_blocks or []) + [block]
        elif kind == "compaction":
            compaction = (compaction or []) + [block]
        if block.get("citations") is not None:
            citations = (citations or []) + [
                [{**c, "supported_text": block.get("text", "")} for c in block["citations"]]
            ]
    if thinking_blocks is not None:
        reasoning = "".join(b.get("thinking") or "" for b in thinking_blocks if isinstance(b.get("thinking"), str))
    return text, citations, thinking_blocks, reasoning, tool_calls, web_results, tool_results, compaction


_STOP_REASONS_KEPT_RAW = ("refusal", "pause_turn")


def _stop_reason_fields(payload) -> dict:
    """``stop_reason_provider_specific_fields``."""
    if not isinstance(payload, dict):
        return {}
    stop_reason, stop_details = payload.get("stop_reason"), payload.get("stop_details")
    if stop_details is not None:
        return {"stop_reason": stop_reason, "stop_details": stop_details}
    if stop_reason in _STOP_REASONS_KEPT_RAW:
        return {"stop_reason": stop_reason}
    return {}


def _refusal_params(payload) -> dict:
    """``refusal_params``: a refusal's explanation becomes ``message.refusal``."""
    if not isinstance(payload, dict) or payload.get("stop_reason") != "refusal":
        return {}
    details = payload.get("stop_details")
    explanation = details.get("explanation") if isinstance(details, dict) else None
    return {"refusal": explanation} if isinstance(explanation, str) and explanation else {}


HOSTED_WEB_TOOL_NAMES = ("web_search", "web_fetch")


def _web_search_call(call_id: str, tool_name: str, tool_input, result):
    """``build_web_search_call``: the Responses API ``web_search_call`` item."""
    from ..types import LiteObject

    content = result.get("content") if isinstance(result, dict) else None
    if tool_name == "web_fetch":
        url = tool_input.get("url") if isinstance(tool_input, dict) else None
        action = LiteObject(type="open_page", url=url if isinstance(url, str) else None)
    else:
        query = tool_input.get("query", "") if isinstance(tool_input, dict) else ""
        items = content if isinstance(content, list) else ()
        action = LiteObject(
            type="search",
            query=query if isinstance(query, str) else "",
            queries=[query] if isinstance(query, str) and query else [],
            sources=[
                LiteObject(type="url", url=i["url"])
                for i in items
                if isinstance(i, dict) and i.get("type") == "web_search_result" and isinstance(i.get("url"), str)
            ],
        )
    if result is None:
        status = "in_progress"
    elif isinstance(content, dict) and content.get("type") == f"{tool_name}_tool_result_error":
        status = "failed"
    else:
        status = "completed"
    return LiteObject(id=f"ws_{call_id}", type="web_search_call", status=status, action=action)


def _code_interpreter_results(tool_results, tool_calls, container_id) -> list:
    import json

    from ..types import LiteObject

    code_by_id = {}
    for tc in tool_calls:
        try:
            args = json.loads(tc["function"].get("arguments", "{}"))
        except (ValueError, TypeError):
            continue
        if isinstance(args, dict) and isinstance(tc.get("id"), str):
            command = args.get("command", "")
            code_by_id[tc["id"]] = command if isinstance(command, str) else ""
    out = []
    for tr in tool_results:
        if tr.get("type") != "bash_code_execution_tool_result":
            continue
        content = tr.get("content", {})
        logs = None
        if isinstance(content, dict):
            text = (content.get("stdout") or "") + (f"STDERR: {content['stderr']}" if content.get("stderr") else "")
            logs = [LiteObject(type="logs", logs=text)] if text else None
        call_id = tr.get("tool_use_id", "")
        out.append(
            LiteObject(
                type="code_interpreter_call",
                id=call_id,
                code=code_by_id.get(call_id, ""),
                container_id=container_id,
                status="completed",
                outputs=logs,
            )
        )
    return out


def _provider_specific_fields(payload, citations, thinking_blocks, web_results, tool_results, compaction, tool_calls, server_ids) -> dict:
    """``AnthropicConfig._build_provider_specific_fields``."""
    fields: dict = {"citations": citations, "thinking_blocks": thinking_blocks}
    for key in ("context_management", "input_transformations"):
        if payload.get(key) is not None:
            fields[key] = payload[key]
    if web_results is not None:
        fields["web_search_results"] = web_results
    by_call = {
        (r.get("tool_use_id"), r.get("type")): r for r in web_results or () if isinstance(r, dict) and isinstance(r.get("tool_use_id"), str)
    }
    calls = [
        _web_search_call(b["id"], b["name"], b["input"], by_call.get((b["id"], f"{b['name']}_tool_result")))
        for b in payload.get("content") or []
        if isinstance(b, dict)
        and b.get("type") == "server_tool_use"
        and b.get("name") in HOSTED_WEB_TOOL_NAMES
        and isinstance(b.get("id"), str)
        and "input" in b
    ]
    if web_results is not None or calls:
        fields["web_search_calls"] = calls
    if tool_results is not None:
        fields["tool_results"] = tool_results
    container = payload.get("container")
    if tool_results is not None and any(r.get("type") != "tool_search_tool_result" for r in tool_results):
        cid = container.get("id") if isinstance(container, dict) else None
        fields["code_interpreter_results"] = _code_interpreter_results(tool_results, tool_calls, cid if isinstance(cid, str) else None)
    if container is not None:
        fields["container"] = container
    if compaction is not None:
        fields["compaction_blocks"] = compaction
    server_calls = [tc for tc in tool_calls if tc["id"] in server_ids]
    if server_calls:
        fields["server_tool_calls"] = server_calls
    return {**fields, **_stop_reason_fields(payload)}


# --- streaming (handler.py ModelResponseIterator, as CustomStreamWrapper emits it) ---


def _loads_stream_chunk(payload: str):
    """A data line's JSON object, or ``None`` for a line that is not one."""
    import json

    if not payload.lstrip().startswith("{"):
        return None
    try:
        decoded = json.loads(payload)
    except json.JSONDecodeError:
        raise
    except (ValueError, RecursionError):
        return None
    return decoded if isinstance(decoded, dict) else None


def stop_reason_fields(delta: dict) -> dict:
    """``stop_reason_provider_specific_fields``."""
    stop_reason, stop_details = delta.get("stop_reason"), delta.get("stop_details")
    if stop_details is not None:
        return {"stop_reason": stop_reason, "stop_details": stop_details}
    if stop_reason in ("refusal", "pause_turn"):
        return {"stop_reason": stop_reason}
    return {}


def refusal_fields(fields: dict) -> dict:
    """``refusal_params``."""
    if fields.get("stop_reason") != "refusal":
        return {}
    details = fields.get("stop_details")
    explanation = details.get("explanation") if isinstance(details, dict) else None
    return {"refusal": explanation} if isinstance(explanation, str) and explanation else {}


class ChatStream:
    """``handler.ModelResponseIterator``: ``parse`` turns one Anthropic event
    into one chunk as litellm's ``chunk_parser`` does; ``feed`` frames SSE lines
    and emits what ``CustomStreamWrapper`` would pass on."""

    def __init__(self, model, *, messages, params):
        import uuid

        from . import _anthropic_envelope as envelope

        self.model = model
        self.id = f"chatcmpl-{uuid.uuid4()}"
        self.include_usage = bool((params.get("stream_options") or {}).get("include_usage"))
        self.json_mode = _json_mode(params)
        schema = None
        if self.json_mode:
            try:
                tools = _map_params(model, params)[0].get("tools") or []
            except exceptions.APIError:
                tools = []
            json_tool = next((t for t in tools if t.get("name") == RESPONSE_FORMAT_TOOL_NAME), None)
            schema = None if json_tool is None else envelope.schema_of(json_tool.get("input_schema"))
        self.response_format_schema = schema
        self.tool_names = tool_name_reverse_map(model, params)
        self.content_blocks: list = []
        self.tool_index = -1
        self.thinking_block_index = -1
        self.cumulative: dict = {}
        self.reasoning_content_chunks: list = []
        self.served_model = None
        self.is_response_format_tool = False
        self.converted_response_format_tool = False
        self._rf_buffer = ""
        self._rf_verdict = "undecided"
        self._split_answer_blocks: tuple = ()
        self._withheld_answer_close = ""
        self._streamed_answer_keys = None
        self._held_prose = ""
        self._schemaless_input_started = False
        self.current_content_block_type = None
        self.web_search_results: list = []
        self.tool_results: list = []
        self._server_tool_inputs: dict = {}
        self._current_server_tool_id = None
        self._current_server_tool_name = ""
        self._server_tool_calls: tuple = ()
        # SSE framing and CustomStreamWrapper state
        self._data_lines: list = []
        self.usage = None
        self.role_sent = False

    # --- one event -> one chunk ---

    def _handle_usage(self, usage: dict) -> Usage:
        self.cumulative = {**self.cumulative, **usage}
        reasoning = "".join(self.reasoning_content_chunks) if self.reasoning_content_chunks else None
        return _usage(self.cumulative, reasoning)

    def _check_empty_tool_call_args(self) -> bool:
        if not self.content_blocks:
            return False
        if self.content_blocks[0]["delta"].get("type") in ("text_delta", "thinking_delta"):
            return False
        args = "".join(
            b["delta"].get("partial_json", "") for b in self.content_blocks if b["delta"].get("type") == "input_json_delta"
        )
        return not args

    def _content_block_delta(self, chunk: dict):
        text, tool_use, thinking_blocks, fields, reasoning = "", None, [], {}, None
        delta = chunk.get("delta") or {}
        if "text" in delta:
            return self._hold_prose(delta["text"]), None, [], {}, None
        self.content_blocks.append(chunk)
        if "partial_json" in delta:
            if self.current_content_block_type == "tool_use":
                tool_use = {
                    "id": None,
                    "type": "function",
                    "function": {"name": None, "arguments": delta["partial_json"]},
                    "index": self.tool_index,
                }
        elif "citation" in delta:
            fields["citation"] = delta["citation"]
        elif "thinking" in delta or "signature" in delta:
            thinking = delta.get("thinking")
            if isinstance(thinking, str) and thinking:
                self.reasoning_content_chunks.append(thinking)
                reasoning = thinking
                thinking_blocks = [{"type": "thinking", "thinking": thinking, "index": self.thinking_block_index}]
                fields["thinking_blocks"] = thinking_blocks
            signature = delta.get("signature")
            if isinstance(signature, str) and signature:
                thinking_blocks = [
                    {"type": "thinking", "thinking": "", "signature": signature, "index": self.thinking_block_index}
                ]
                fields["thinking_blocks"] = thinking_blocks
                if reasoning is None:
                    reasoning = ""
        return text, tool_use, thinking_blocks, fields, reasoning

    def parse(self, chunk: dict) -> ModelResponseStream:
        import json

        kind = chunk.get("type", "") or ""
        text, tool_use, finish_reason, usage = "", None, "", None
        fields: dict = {}
        reasoning = None
        thinking_blocks = None
        if kind == "content_block_delta":
            text, tool_use, thinking_blocks, fields, reasoning = self._content_block_delta(chunk)
        elif kind == "content_block_start":
            block = chunk.get("content_block") or {}
            self.content_blocks = []
            self.current_content_block_type = block.get("type")
            btype = self.current_content_block_type
            if btype in ("thinking", "redacted_thinking"):
                self.thinking_block_index += 1
            if btype == "text":
                text = self._release_answer_close() + self._hold_prose(block.get("text", ""))
            elif btype in ("tool_use", "server_tool_use"):
                name = block.get("name")
                if btype == "tool_use":
                    name = self.tool_names.get(name, name)
                    self.tool_index += 1
                    tool_use = {
                        "id": block.get("id"),
                        "type": "function",
                        "function": {"name": name, "arguments": ""},
                        "index": self.tool_index,
                    }
                else:
                    self._current_server_tool_id = block.get("id")
                    self._current_server_tool_name = name
                    self._server_tool_inputs[self._current_server_tool_id] = block.get("input", {})
                caller = block.get("caller")
                if caller and tool_use is not None:
                    tool_use["caller"] = caller
            elif btype == "redacted_thinking":
                thinking_blocks = [{"type": "redacted_thinking", "data": block.get("data"), "index": self.thinking_block_index}]
                fields["thinking_blocks"] = thinking_blocks
            elif isinstance(btype, str) and btype.endswith("_tool_result"):
                if btype in ("web_search_tool_result", "web_fetch_tool_result"):
                    self.web_search_results.append(block)
                    fields["web_search_results"] = self.web_search_results
                else:
                    self.tool_results.append(block)
                    fields["tool_results"] = self.tool_results
        elif kind == "content_block_stop":
            btype = self.current_content_block_type
            if btype in ("tool_use", "server_tool_use"):
                if btype == "tool_use" and self._check_empty_tool_call_args():
                    tool_use = {"id": None, "type": "function", "function": {"name": None, "arguments": "{}"}, "index": self.tool_index}
                if btype == "server_tool_use" and self._current_server_tool_id:
                    args = "".join(
                        b["delta"].get("partial_json") or ""
                        for b in self.content_blocks
                        if b["delta"].get("type") == "input_json_delta" and isinstance(b["delta"].get("partial_json"), str)
                    )
                    if args:
                        try:
                            self._server_tool_inputs[self._current_server_tool_id] = json.loads(args)
                        except ValueError:
                            pass
                    server_input = self._server_tool_inputs.get(self._current_server_tool_id, {})
                    self._server_tool_calls = (
                        *self._server_tool_calls,
                        {
                            "id": self._current_server_tool_id,
                            "type": "function",
                            "function": {"name": self._current_server_tool_name, "arguments": args or json.dumps(server_input)},
                            "index": len(self._server_tool_calls),
                        },
                    )
                    fields["server_tool_calls"] = list(self._server_tool_calls)
                    self._current_server_tool_id = None
            if self.is_response_format_tool:
                text = self._flush_response_format_buffer()
            self.is_response_format_tool = False
            self.current_content_block_type = None
        elif kind == "message_delta":
            delta = chunk.get("delta") or {}
            provider_finish = _finish_reason(delta.get("stop_reason", "stop") or "stop")
            only_json_tool = provider_finish == "tool_calls" and self.converted_response_format_tool and self.tool_index < 0
            finish_reason = "stop" if only_json_tool else provider_finish
            if "usage" in chunk:
                usage = self._handle_usage(chunk["usage"])
            fields.update(stop_reason_fields(delta))
            text = self._release_answer_close() + self._drain_split_answer_blocks() + self._release_held_prose()
        elif kind == "message_start":
            message = chunk.get("message") or {}
            if "model" in message:
                self.served_model = message["model"]
            if message.get("input_transformations") is not None:
                fields["input_transformations"] = message["input_transformations"]
            if "usage" in message:
                usage = self._handle_usage(message["usage"])
        elif kind == "error":
            err = chunk.get("error") or {}
            raise exceptions.InternalServerError(
                message=f"AnthropicException - {err.get('message') or chunk}",
                llm_provider=PROVIDER,
                model=self.model,
            )
        text, tool_use = self._handle_json_mode_chunk(text + self._settle_held_prose(tool_use), tool_use)
        delta = {
            "content": text,
            "tool_calls": [tool_use] if tool_use is not None else None,
            "provider_specific_fields": fields or None,
            "thinking_blocks": thinking_blocks or None,
            "reasoning_content": reasoning,
            **refusal_fields(fields),
        }
        return ModelResponseStream(
            id=self.id,
            model=self.served_model,
            choices=[{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            usage=usage,
        )

    # --- json mode (the response_format tool streams as content) ---

    def _handle_json_mode_chunk(self, text, tool_use):
        if not self.json_mode or tool_use is None:
            return text, tool_use
        if tool_use.get("id") is not None:
            self.is_response_format_tool = tool_use["function"].get("name") == RESPONSE_FORMAT_TOOL_NAME
            if self.is_response_format_tool:
                self.tool_index -= 1
        if self.is_response_format_tool:
            self.converted_response_format_tool = True
            if self.response_format_schema is not None:
                return self._stream_response_format_fragment(tool_use), None
            return self._stream_schemaless_fragment(tool_use), None
        return text, tool_use

    def _stream_schemaless_fragment(self, tool_use) -> str:
        from ._anthropic_envelope import unwrapped_values_answer

        fragment = tool_use["function"].get("arguments") or ""
        if tool_use.get("id") is not None:
            self._schemaless_input_started = False
        first = not self._schemaless_input_started
        self._schemaless_input_started = self._schemaless_input_started or bool(fragment.strip())
        return unwrapped_values_answer(fragment) if first else fragment

    def _stream_response_format_fragment(self, tool_use) -> str:
        from ._anthropic_envelope import envelope_verdict

        if tool_use.get("id") is not None:
            self._rf_buffer = ""
            held_back = self._split_answer_blocks or self._streamed_answer_keys is not None
            self._rf_verdict = "hold" if held_back else "undecided"
            return ""
        fragment = tool_use["function"].get("arguments") or ""
        self._rf_buffer += fragment
        if self._rf_verdict == "pass_through":
            return self._withhold_answer_close(fragment)
        if self._rf_verdict == "hold":
            return ""
        self._rf_verdict = envelope_verdict(self._rf_buffer, self.response_format_schema, RESPONSE_FORMAT_TOOL_NAME)
        return self._withhold_answer_close(self._rf_buffer) if self._rf_verdict == "pass_through" else ""

    def _hold_prose(self, text: str) -> str:
        if not self.json_mode or self.response_format_schema is None:
            return text
        self._held_prose += text
        return ""

    def _settle_held_prose(self, tool_use) -> str:
        if tool_use is None or tool_use.get("id") is None or self.current_content_block_type != "tool_use":
            return ""
        held, self._held_prose = self._held_prose, ""
        return "" if tool_use["function"].get("name") == RESPONSE_FORMAT_TOOL_NAME else held

    def _release_held_prose(self) -> str:
        held, self._held_prose = self._held_prose, ""
        return "" if self.converted_response_format_tool else held

    def _withhold_answer_close(self, text: str) -> str:
        pending = self._withheld_answer_close + text
        body = pending.rstrip()
        cut = len(body) - 1 if body.endswith("}") else len(pending)
        self._withheld_answer_close = pending[cut:]
        return pending[:cut]

    def _release_answer_close(self) -> str:
        close, self._withheld_answer_close = self._withheld_answer_close, ""
        self._streamed_answer_keys = None
        return close

    def _join_streamed_answer(self, held: str, schema):
        from ._anthropic_envelope import answer_json, partial_answer

        streamed = self._streamed_answer_keys
        answer = partial_answer(held, schema)
        if streamed is None or answer is None or not streamed.isdisjoint(answer):
            return None
        self._streamed_answer_keys = streamed | frozenset(answer)
        separator = ", " if streamed else ""
        return f"{separator}{answer_json(answer)[1:-1]}" if answer else ""

    def _flush_response_format_buffer(self) -> str:
        from ._anthropic_envelope import held_answer, names_a_property, partial_answer

        schema = self.response_format_schema
        if schema is None:
            return ""
        held, verdict = self._rf_buffer, self._rf_verdict
        self._rf_buffer, self._rf_verdict = "", "undecided"
        if verdict == "pass_through":
            answer = partial_answer(held, schema)
            close = "" if answer is not None else self._release_answer_close()
            self._streamed_answer_keys = None if answer is None else frozenset(answer)
            return close
        joined = self._join_streamed_answer(held, schema)
        if joined is not None:
            return joined
        released = self._release_answer_close()
        if self._split_answer_blocks or names_a_property(held, schema):
            self._split_answer_blocks = (*self._split_answer_blocks, held)
            return released
        return released + (held_answer(held, schema, RESPONSE_FORMAT_TOOL_NAME) if held else "")

    def _drain_split_answer_blocks(self) -> str:
        from ._anthropic_envelope import split_answer_text

        blocks, self._split_answer_blocks = self._split_answer_blocks, ()
        if self.response_format_schema is None or not blocks:
            return ""
        return split_answer_text(blocks, self.response_format_schema, RESPONSE_FORMAT_TOOL_NAME)

    def cut_text(self) -> str:
        """``cut_stream_chunk``: what is still held when the stream ends early."""
        unsent = self._flush_response_format_buffer() if self._rf_buffer else ""
        return unsent + self._release_answer_close() + self._drain_split_answer_blocks() + self._release_held_prose()

    # --- SSE framing and CustomStreamWrapper emission ---

    def _emit(self, raw: ModelResponseStream) -> list:
        if getattr(raw, "usage", None) is not None:
            self.usage = raw.usage
        choice = raw.choices[0]
        d = choice.delta
        finish = choice.finish_reason or None
        has = bool(d.content) or bool(d.tool_calls) or bool(getattr(d, "thinking_blocks", None))
        has = has or getattr(d, "reasoning_content", None) is not None
        has = has or bool(getattr(d, "provider_specific_fields", None)) or bool(getattr(d, "refusal", None))
        if not has and finish is None:
            return []
        side = d.tool_calls or getattr(d, "thinking_blocks", None) or getattr(d, "reasoning_content", None) is not None
        delta = {"content": d.content or ("" if side else None), "tool_calls": d.tool_calls}
        for key in ("reasoning_content", "thinking_blocks", "provider_specific_fields", "refusal"):
            value = getattr(d, key, None)
            if value is not None:
                delta[key] = value
        if not self.role_sent and finish is None:
            delta["role"] = "assistant"
            self.role_sent = True
        chunk = ModelResponseStream(id=self.id, model=self.model, choices=[{"index": 0, "delta": delta, "finish_reason": finish}])
        if self.served_model is not None:
            chunk._hidden_params["provider_response_model"] = self.served_model
        return [chunk]

    def _dispatch(self) -> list:
        import json

        if not self._data_lines:
            return []
        payload = "\n".join(self._data_lines)
        self._data_lines = []
        try:
            event = _loads_stream_chunk(payload)
        except json.JSONDecodeError:
            return []
        return [] if event is None else self._emit(self.parse(event))

    def feed(self, line: str) -> list:
        import json

        line = line.rstrip("\r\n")
        if not line:
            return self._dispatch()
        if not line.startswith("data:"):
            return []
        data = line[5:]
        if data.startswith(" "):
            data = data[1:]
        if not self._data_lines:
            # A whole JSON object on one line goes out at once (litellm parses each data line).
            try:
                event = _loads_stream_chunk(data)
            except json.JSONDecodeError:
                self._data_lines.append(data)
                return []
            return [] if event is None else self._emit(self.parse(event))
        self._data_lines.append(data)
        return []

    def finish(self) -> list:
        out = self._dispatch()
        text = self.cut_text()
        if text:
            out.append(ModelResponseStream(id=self.id, model=self.model, choices=[{"index": 0, "delta": {"content": text}, "finish_reason": None}]))
        if self.include_usage and self.usage is not None:
            out.append(ModelResponseStream(id=self.id, model=self.model, choices=[], usage=self.usage))
        return out


# --- reply headers (common_utils.process_anthropic_headers) ---

_OPENAI_RESPONSE_HEADERS = (
    "x-ratelimit-remaining-requests",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-limit-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-reset-requests",
    "x-ratelimit-reset-tokens",
)
_RATELIMIT_TO_OPENAI_HEADERS = {
    "anthropic-ratelimit-requests-limit": "x-ratelimit-limit-requests",
    "anthropic-ratelimit-requests-remaining": "x-ratelimit-remaining-requests",
    "anthropic-ratelimit-tokens-limit": "x-ratelimit-limit-tokens",
    "anthropic-ratelimit-tokens-remaining": "x-ratelimit-remaining-tokens",
}


def process_anthropic_headers(headers) -> dict:
    """Every reply header as ``llm_provider-<name>``, OpenAI rate-limit headers
    as sent, Anthropic's rate-limit headers under the OpenAI names (they win)."""
    out = {f"llm_provider-{k}": v for k, v in headers.items()}
    out.update({k: v for k, v in headers.items() if k in _OPENAI_RESPONSE_HEADERS})
    out.update({o: headers[a] for a, o in _RATELIMIT_TO_OPENAI_HEADERS.items() if a in headers})
    return out


def hidden_headers(headers) -> dict:
    """``_hidden_params["additional_headers"]`` as litellm's Anthropic chat records it."""
    return {"additional_headers": process_anthropic_headers(dict(headers.items()))}


# --- errors (exception_mapping_utils._map_anthropic_exception) ---

_CONTEXT_WINDOW_STRINGS = (
    "exceed context limit",
    "this model's maximum context length is",
    "requested token count exceeds the model's maximum context length",
    "string too long. expected a string with maximum length",
    "model's maximum context limit",
    "is longer than the model's context length",
    "input tokens exceed the configured limit",
    "`inputs` tokens + `max_new_tokens` must be",
    "exceeds the available context size",
    "exceeds the maximum number of tokens allowed",
    '"code": "context_length_exceeded"',
    "prompt is too long",
)


def _is_context_window(error_str: str) -> bool:
    low = error_str.lower()
    if "string_above_max_length" in low:
        return False
    if "invalid 'user'" in low and "string too long" in low:
        return False
    if any(s in low for s in _CONTEXT_WINDOW_STRINGS):
        return True
    return "current length is" in low and "while limit is" in low


def error_for(status, text, headers, model):
    error_str = text

    def make(cls, prefix="AnthropicException", suffix="", **kw):
        return cls(message=f"{prefix} - {error_str}{suffix}", llm_provider=PROVIDER, model=model, **kw)

    if "prompt is too long" in error_str or "prompt: length" in error_str or _is_context_window(error_str):
        return make(exceptions.ContextWindowExceededError, "AnthropicError")
    if "overloaded_error" in error_str or "Overloaded" in error_str:
        return make(exceptions.InternalServerError, "AnthropicError", provider_status_code=529 if status >= 500 else None)
    if "Invalid API Key" in error_str:
        return make(exceptions.AuthenticationError, "AnthropicError")
    if "content filtering policy" in error_str:
        return make(exceptions.ContentPolicyViolationError, "AnthropicError")
    if status == 401:
        return make(exceptions.AuthenticationError)
    if status == 403:
        return make(exceptions.PermissionDeniedError)
    if status in (400, 413):
        return make(exceptions.BadRequestError)
    if status == 404:
        return make(exceptions.NotFoundError)
    if status == 408:
        return make(exceptions.Timeout)
    if status == 429:
        return make(exceptions.RateLimitError)
    if status in (500, 529):
        return make(
            exceptions.InternalServerError,
            suffix=". Handle with `litellm.InternalServerError`.",
            provider_status_code=status,
        )
    if status == 502:
        return make(exceptions.BadGatewayError, "AnthropicException BadGatewayError")
    if status == 503:
        return make(exceptions.ServiceUnavailableError, suffix=". Handle with `litellm.ServiceUnavailableError`.")
    if status == 504:
        return make(exceptions.Timeout, "AnthropicException Timeout")
    return None
