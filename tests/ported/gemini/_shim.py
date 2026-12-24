"""litellm's Gemini helper names over literllm's provider functions, so ported tests keep
litellm's call shapes. Only literllm is imported."""

import literllm
from literllm import BadRequestError, Message, UnsupportedParamsError  # noqa: F401
from literllm.providers import gemini as _g

THOUGHT_SIGNATURE_SEPARATOR = _g.THOUGHT_SIGNATURE_SEPARATOR


def get_dummy_thought_signature():
    return _g.DUMMY_THOUGHT_SIGNATURE


def encode_tool_call_id_with_signature(base_id, signature):
    return f"{base_id}{THOUGHT_SIGNATURE_SEPARATOR}{signature}" if signature else base_id


def get_thought_signature_from_tool(tool):
    return _g._thought_signature_of(tool)


def _plain_messages(messages):
    return [m.model_dump() if hasattr(m, "model_dump") else m for m in messages]


def gemini_convert_messages_with_history(messages, model=None, custom_llm_provider=None, litellm_params=None, **_):
    return _g.convert_messages(_plain_messages(messages), model or "")


def convert_to_gemini_tool_call_invoke(message, model=None):
    return _g._tool_call_parts(_g._plain(message), model or "", False)


def convert_to_gemini_tool_call_result(message, last_message_with_tool_calls=None, model=None, **_):
    calls = (last_message_with_tool_calls or {}).get("tool_calls") or []
    parts = _g._tool_result_parts(message, [_g._plain(c) for c in calls], False, model)
    # litellm answers a parts list when media rides along, else the one part.
    return parts if len(parts) > 1 or "parts" in parts[0]["function_response"] else parts[0]


class VertexGeminiConfig:
    def get_assistant_content_message(self, parts):
        return _g._content_and_reasoning(parts)

    def _extract_thought_signatures_from_parts(self, parts):
        return [p["thoughtSignature"] for p in parts if p.get("thoughtSignature") is not None] or None

    @staticmethod
    def _transform_parts(parts, cumulative_tool_call_idx=0, is_function_call=False, **_):
        calls, idx = _g._tool_calls(parts, cumulative_tool_call_idx)
        if is_function_call:
            function = {"name": calls[0]["function"]["name"], "arguments": calls[0]["function"]["arguments"]} if calls else None
            sig = (calls[0].get("provider_specific_fields") or {}) if calls else {}
            if function is not None and sig:
                function["provider_specific_fields"] = sig
            return function, None, idx
        return None, calls or None, idx


model_cost = literllm.model_cost

ContentType = PartType = BlobType = HttpxPartType = AllMessageValues = ChatCompletionToolMessage = dict


def transform_request_body(messages, model, optional_params=None, custom_llm_provider=None, litellm_params=None, **_):
    return _g.chat_body(model, _plain_messages(messages), dict(optional_params or {}))


class _Missing:
    """A litellm helper literllm has no counterpart for; using it fails the test."""

    def __init__(self, name):
        self.name = name

    def __call__(self, *a, **k):
        raise NotImplementedError(self.name)

    def __getattr__(self, attr):
        raise NotImplementedError(f"{self.name}.{attr}")


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return _Missing(name)

_get_highest_media_resolution = _g.highest_media_resolution
_extract_max_media_resolution_from_messages = _g.max_media_resolution


class GoogleAIStudioGeminiConfig:
    def _transform_messages(self, messages, model=None, **_):
        return _g.convert_messages(_plain_messages(messages), model or "")


def _process_gemini_media(image_url, format=None, media_resolution_enum=None, model=None, video_metadata=None, **_):
    detail = {v: k for k, v in _g._MEDIA_RESOLUTIONS.items()}.get((media_resolution_enum or {}).get("level"))
    return _g._media_part(image_url, format, detail=detail, video_metadata=video_metadata, model=model)
