"""Gemini through Google AI Studio (``generativelanguage.googleapis.com``).

Ported from litellm 1.113.3: ``llms/gemini/chat/transformation.py``,
``llms/vertex_ai/gemini/transformation.py`` and
``vertex_and_google_ai_studio_gemini.py`` (chat, streaming, usage),
``litellm_core_utils/prompt_templates/factory.py`` (tool calls, thought
signatures), ``litellm_core_utils/exception_mapping_utils.py``
(``_map_vertex_exception``) and ``llms/gemini/image_generation/``,
``empty_image_response.py``, ``image_usage_transformation.py`` (images).
"""

from __future__ import annotations

import re

from .. import exceptions
from .._http import Request
from ..types import ModelResponse, ModelResponseStream

API_KEY_ENV = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
API_BASE_ENV = ("GEMINI_API_BASE",)
DEFAULT_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
PROVIDER = "gemini"

THOUGHT_SIGNATURE_SEPARATOR = "__thought__"
# base64 of b"skip_thought_signature_validator" (factory.get_dummy_thought_signature).
DUMMY_THOUGHT_SIGNATURE = "c2tpcF90aG91Z2h0X3NpZ25hdHVyZV92YWxpZGF0b3I="

FINISH_REASONS = {
    "FINISH_REASON_UNSPECIFIED": "stop",
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "CONTINUATION": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "LANGUAGE": "content_filter",
    "OTHER": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
    "MALFORMED_FUNCTION_CALL": "stop",
    "IMAGE_SAFETY": "content_filter",
    "IMAGE_PROHIBITED_CONTENT": "content_filter",
    "TOO_MANY_TOOL_CALLS": "stop",
    "MALFORMED_RESPONSE": "stop",
    "NO_IMAGE": "content_filter",
    "IMAGE_RECITATION": "content_filter",
    "IMAGE_OTHER": "content_filter",
    "ESCALATION": "content_filter",
    "UNEXPECTED_TOOL_CALL": "stop",
    "MISSING_THOUGHT_SIGNATURE": "stop",
}
# Finish reasons that turn the whole reply into a content-filter answer.
FLAGGED_FINISH_REASONS = frozenset(
    {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT"}
)

# Reasoning-effort thinking budgets for models before Gemini 3 (litellm/constants.py).
THINKING_BUDGETS = {"low": 1024, "medium": 2048, "high": 4096}
SUPPORTED_REASONING_EFFORTS = ("minimal", "low", "medium", "high", "none", "disable")
SENT_SERVICE_TIERS = frozenset({"priority", "flex", "standard"})
PROVIDER_DEFAULT_SERVICE_TIERS = frozenset({"auto", "default", "unspecified"})
SERVICE_TIER_ALIASES = {"standard_only": "standard", "auto": "priority", "default": "standard"}

_PRE_GEMINI_3 = re.compile(r"^gemini-(?:[12](?:\.\d+)?|exp|(?:pro|flash)(?!-(?:lite-)?latest$))(?:-|$)")
_MIME_ALIASES = {"image/jpg": "image/jpeg"}
_GEMINI_FILES_PREFIXES = (
    "https://generativelanguage.googleapis.com/v1beta/files/",
    "https://generativelanguage.googleapis.com/v1/files/",
)
# litellm vertex_ai/common_utils._YOUTUBE_VIDEO_URL: the links Gemini fetches itself.
_YOUTUBE = re.compile(
    r"(?i:https?://(?:(?:www|m)\.)?youtube\.com(?::443)?/)(?:watch\?(?:[^#]*&)?v=|shorts/|embed/)[\w-]"
    r"|(?i:https?://youtu\.be(?::443)?/)[\w-]"
)
# litellm file_id_utils.get_image_mime_type_from_url, checked before the mimetypes fallback.
_URL_EXTENSION_MIMES = (
    ((".jpg", ".jpeg"), "image/jpeg"), ((".png",), "image/png"), ((".webp",), "image/webp"),
    ((".mp4",), "video/mp4"), ((".mov",), "video/mov"), ((".mpeg", ".mpg"), "video/mpeg"), ((".avi",), "video/avi"),
    ((".wmv",), "video/wmv"), ((".mpegps",), "video/mpegps"), ((".flv",), "video/flv"), ((".mp3",), "audio/mp3"),
    ((".wav",), "audio/wav"), ((".ogg",), "audio/ogg"), ((".pdf",), "application/pdf"), ((".txt",), "text/plain"),
)
_MEDIA_RESOLUTIONS = {"low": "MEDIA_RESOLUTION_LOW", "medium": "MEDIA_RESOLUTION_MEDIUM",
                      "high": "MEDIA_RESOLUTION_HIGH", "ultra_high": "MEDIA_RESOLUTION_ULTRA_HIGH"}
_VIDEO_METADATA_KEYS = {"fps": "fps", "start_offset": "startOffset", "end_offset": "endOffset"}


# ---------------------------------------------------------------- model facts


def _info(model: str) -> dict:
    from .._models import model_info

    return model_info(model, PROVIDER) or {}


def is_gemini_3_or_newer(model: str) -> bool:
    name = model.split("/")[-1].lower()
    fine_tuned = name.isdigit() or (model.startswith("gemini/") and not name.startswith("gemini-"))
    if not name or fine_tuned or name.startswith("gemma-"):
        return False
    return not _PRE_GEMINI_3.match(name)


def supports_sampling_params(model: str) -> bool:
    """``supports_sampling_params`` from the price map; a model it says nothing about keeps them."""
    from .._models import model_cost

    rows = model_cost()
    bare = model.split("/")[-1]
    for key in (model, bare, f"vertex_ai/{bare}", f"gemini/{bare}"):
        flag = (rows.get(key) or {}).get("supports_sampling_params")
        if isinstance(flag, bool):
            return flag
    return True


def _route_flag(model: str, key: str) -> bool:
    """A boolean map flag read route row first (``gemini/<name>``), then the bare row; a row without it defers."""
    from .._models import model_cost

    rows = model_cost()
    bare = model.split("/")[-1]
    for row_key in (f"gemini/{bare}", bare):
        flag = (rows.get(row_key) or {}).get(key)
        if isinstance(flag, bool):
            return flag
    return False


def _supports(model: str, key: str) -> bool:
    return bool(_info(model).get(key))


def _supports_reasoning(model: str) -> bool:
    return _supports(model, "supports_reasoning") or is_gemini_3_or_newer(model)


def response_format_from_class(response_format) -> dict:
    """``VertexGeminiConfig.get_json_schema_from_pydantic_object``: ``model_json_schema()``
    with ``$ref`` kept, since the strict form's inlining overruns Gemini's nesting limit."""
    from .._response_format import plain_response_format_param

    return plain_response_format_param(response_format)


def supported_params(model: str, request_type: str = "chat_completion") -> list[str]:
    """The chat keywords literllm maps for this model (D8): a subset of
    litellm's ``GoogleAIStudioGeminiConfig.get_supported_openai_params``."""
    params = ["temperature", "top_p"] if supports_sampling_params(model) else []
    params += [
        "max_tokens",
        "max_completion_tokens",
        "stream",
        "tools",
        "tool_choice",
        "response_format",
        "stop",
        "web_search_options",
        "service_tier",
    ]
    if _supports_reasoning(model):
        params.append("reasoning_effort")
    return params


def unsupported_params_error(model: str, params: list) -> exceptions.UnsupportedParamsError:
    """litellm's ``reject_unsupported_sampling_param`` for a model the map flags
    ``supports_sampling_params: false``; ``None`` leaves the generic message."""
    sampling = [p for p in params if p in ("temperature", "top_p")]
    if not sampling or supports_sampling_params(model):
        return None
    return exceptions.UnsupportedParamsError(
        message=(
            f"{model} does not support {sampling[0]}: the model map flags it `supports_sampling_params: false` "
            "because Google ignores sampling params on this model. "
            "To drop unsupported params, set `litellm.drop_params = True`."
        ),
        llm_provider=None,
        model=None,
        status_code=400,
    )


def _unsupported(message: str) -> exceptions.UnsupportedParamsError:
    # litellm raises these from parameter mapping with no provider or model set.
    return exceptions.UnsupportedParamsError(message=message, llm_provider=None, model=None, status_code=400)


# ---------------------------------------------------------------- request


def _url(api_base: str, model: str, endpoint: str) -> str:
    """litellm's ``join_api_base(api_base, f"models/{model}:{endpoint}")``."""
    return f"{api_base.rstrip('/')}/models/{model}:{endpoint}"


def _headers(api_key: str, params: dict) -> dict:
    headers = {"x-goog-api-key": api_key, "content-type": "application/json"}
    headers.update(params.get("extra_headers") or {})
    return headers


def _mime(mime: str) -> str:
    m = mime.split(";", 1)[0].strip().lower()
    return _MIME_ALIASES.get(m, m)


def _url_table_mime(url: str) -> str | None:
    """litellm's ``get_image_mime_type_from_url``: the extension table only."""
    from urllib.parse import urlsplit

    path = urlsplit(url.lower()).path
    for extensions, mime in _URL_EXTENSION_MIMES:
        if path.endswith(extensions):
            return mime
    return None


def _download_refused(url: str):
    return exceptions.BadRequestError(
        message=f"literllm does not download media URLs; pass a data URL or a Gemini Files API URI: {url}",
        llm_provider=PROVIDER,
        model=None,
    )


def _remote(value) -> str | None:
    return value if isinstance(value, str) and value.startswith(("http://", "https://")) else None


def _part_remote_url(part) -> str | None:
    """The URL litellm's inline_remote_media would download for this part: an
    ``image_url`` URL, a ``file`` part's ``file_id`` URL, or an Anthropic-style
    ``image``/``document`` block with a ``url`` source."""
    if not isinstance(part, dict):
        return None
    kind = part.get("type")
    if kind == "image_url":
        inner = part.get("image_url")
        return _remote(inner.get("url") if isinstance(inner, dict) else inner)
    if kind == "file" and isinstance(part.get("file"), dict):
        return _remote(part["file"].get("file_id"))
    if kind in ("image", "document") and isinstance(part.get("source"), dict) and part["source"].get("type") == "url":
        return _remote(part["source"].get("url"))
    return None


def refuse_downloads(messages) -> None:
    """D16: on Google AI Studio litellm downloads and inlines every such URL that
    Gemini cannot fetch itself (inline_remote_media with _ai_studio_inlines, sync
    and async); literllm refuses before sending anything."""
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        for part in content if isinstance(content, list) else ():
            url = _part_remote_url(part)
            if url is not None and not (url.startswith(_GEMINI_FILES_PREFIXES) or _YOUTUBE.match(url)):
                raise _download_refused(url)


def _guess_mime(url: str) -> str | None:
    import mimetypes
    from urllib.parse import urlsplit

    path = urlsplit(url.lower()).path
    for extensions, mime in _URL_EXTENSION_MIMES:
        if path.endswith(extensions):
            return mime
    return mimetypes.guess_type(url.split("?", 1)[0])[0]


def _normalize_youtube(url: str) -> str:
    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(url)
    return urlunsplit(parts._replace(scheme=parts.scheme.lower(), netloc=parts.hostname or parts.netloc))


def _supports_part_media_resolution(model: str) -> bool:
    flag = _info(model).get("supports_part_media_resolution")
    return flag if isinstance(flag, bool) else is_gemini_3_or_newer(model)


def _media_part(url: str, fmt: str | None = None, *, detail=None, video_metadata=None, model=None) -> dict:
    """litellm ``process_gemini_media`` plus ``_apply_gemini_metadata``: per-part
    ``media_resolution`` (models that take it) and ``video_metadata``."""
    part = _media_source_part(url, fmt)
    if model is not None:
        level = _MEDIA_RESOLUTIONS.get(detail) if isinstance(detail, str) else None
        if level is not None and _supports_part_media_resolution(model):
            part["media_resolution"] = {"level": level}
        if isinstance(video_metadata, dict):
            meta = {g: video_metadata[o] for o, g in _VIDEO_METADATA_KEYS.items() if o in video_metadata}
            if meta:
                part["video_metadata"] = meta
    return part


def _media_source_part(url: str, fmt: str | None = None) -> dict:
    if url.startswith("data:") and ";base64," in url:
        head, data = url[5:].split(";base64,", 1)
        return {"inline_data": {"data": data, "mime_type": fmt or head}}
    if url.startswith(_GEMINI_FILES_PREFIXES) or _YOUTUBE.match(url):
        youtube = bool(_YOUTUBE.match(url))
        mime = fmt or ("video/mp4" if youtube else None)
        uri = _normalize_youtube(url) if youtube else url
        return {"file_data": {"mime_type": mime, "file_uri": uri} if mime else {"file_uri": uri}}
    # litellm's process_gemini_media passes an https URL whose type it knows as
    # file_data and downloads any other http(s) URL; literllm refuses that one
    # before sending anything (D16).
    if url.startswith("https://") and (fmt or _url_table_mime(url)):
        return {"file_data": {"mime_type": _mime(fmt or _url_table_mime(url)), "file_uri": url}}
    if url.startswith(("http://", "https://")):
        raise _download_refused(url)
    # gs:// and other URIs go through as file_data, as before.
    mime = fmt or _guess_mime(url)
    if mime is None:
        raise exceptions.BadRequestError(
            message=f"Unable to determine mime type for {url}; set it with file.format", llm_provider=PROVIDER, model=None
        )
    return {"file_data": {"mime_type": _mime(mime), "file_uri": url}}


_MEDIA_RESOLUTION_RANK = {"low": 1, "medium": 2, "high": 3, "ultra_high": 4}


def highest_media_resolution(current, new):
    """The higher of two ``detail`` values: ultra_high > high > medium > low > None."""
    if _MEDIA_RESOLUTION_RANK.get(new or "", 0) > _MEDIA_RESOLUTION_RANK.get(current or "", 0):
        return new
    return current


def _part_detail(element: dict):
    kind = element.get("type")
    if kind in ("image_url", "image", "input_image", "video_url"):
        inner = element.get(kind if kind == "video_url" else "image_url")
        fields = {**element, **(inner if isinstance(inner, dict) else {})}
        return fields.get("detail")
    if kind in ("file", "input_file"):
        nested = element.get("file")
        f = {**element, **(nested if isinstance(nested, dict) else {})}
        return f.get("resolution") or f.get("detail")
    return None


def max_media_resolution(messages: list):
    """The highest ``detail`` over every media part (litellm ``_extract_max_media_resolution_from_messages``)."""
    best = None
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            for element in content:
                if isinstance(element, dict):
                    detail = _part_detail(element)
                    if isinstance(detail, str):
                        best = highest_media_resolution(best, detail)
    return best


def _content_media_part(element: dict, model: str | None = None, *, prefer_file_id: bool = True) -> dict | None:
    """One OpenAI content part as a Gemini part. User and system turns take a file's
    ``file_id`` over its ``file_data``; assistant turns and tool results the reverse."""
    kind = element.get("type")
    source_block = element.get("source")
    if kind == "image" and isinstance(source_block, dict) and source_block.get("type") == "base64":
        return {"inline_data": {"data": source_block.get("data"), "mime_type": source_block.get("media_type")}}
    if kind == "video_url":
        video = element.get("video_url")
        fields = {**element, **(video if isinstance(video, dict) else {})}
        url = video if isinstance(video, str) else fields.get("url")
        if not isinstance(url, str) or not url:
            raise exceptions.BadRequestError(
                message="Invalid message content: element type is 'video_url' but it has no 'url'",
                llm_provider=PROVIDER,
                model=model or "",
            )
        fmt = fields.get("format") or fields.get("mime_type") or fields.get("content_type")
        part = _media_part(
            url, fmt if isinstance(fmt, str) else None,
            detail=fields.get("detail"), video_metadata=fields.get("video_metadata"), model=model,
        )
        media = part.get("inline_data") or part.get("file_data") or {}
        mime = media.get("mime_type")
        if mime and not mime.startswith("video/"):
            raise exceptions.BadRequestError(
                message=f"Invalid message content: video_url must link a video file or a YouTube video, but it holds "
                f"{mime}. Link the video itself or set drop_params=True.",
                llm_provider=PROVIDER,
                model=model or "",
            )
        return part
    if kind in ("image_url", "image", "input_image"):
        image = element.get("image_url")
        if image is None:
            raise exceptions.BadRequestError(
                message="Invalid message content: element type is 'image_url' but 'image_url' field is missing ",
                llm_provider="vertex_ai",
                model=None,
            )
        url = image if isinstance(image, str) else image.get("url")
        fields = {**element, **(image if isinstance(image, dict) else {})}
        fmt = fields.get("format") or fields.get("mime_type") or fields.get("content_type")
        fmt = fmt if isinstance(fmt, str) else None
        if url is None:
            raise exceptions.BadRequestError(
                message="Invalid message content: element type is 'image_url' but 'url' field is missing inside "
                "'image_url' ",
                llm_provider="vertex_ai",
                model=None,
            )
        return _media_part(url, fmt, detail=fields.get("detail"), video_metadata=fields.get("video_metadata"), model=model)
    if kind == "input_audio":
        audio = element.get("input_audio") or {}
        data, fmt = audio.get("data"), audio.get("format")
        if not isinstance(data, str) or not isinstance(fmt, str):
            return None
        return {"inline_data": {"data": data, "mime_type": fmt if fmt.startswith("audio/") else f"audio/{fmt}"}}
    if kind in ("file", "input_file"):
        nested = element.get("file")
        f = {**element, **(nested if isinstance(nested, dict) else {})}
        file_data = element.get("file_data") or f.get("file_data") or (nested if isinstance(nested, str) else None)
        file_id = f.get("file_id") or f.get("file_url")
        fmt = f.get("format") or f.get("mime_type") or f.get("content_type")
        order = (file_id, file_data) if prefer_file_id else (file_data, file_id)
        source = next((v for v in order if isinstance(v, str) and v), None)
        if source is None:
            if nested is None and kind == "file":
                raise exceptions.BadRequestError(
                    message="Content block has type='file' but is missing the required 'file' field",
                    llm_provider=PROVIDER,
                    model=None,
                )
            raise exceptions.BadRequestError(
                message="Unknown file type. Please pass in a file_id or file_data", llm_provider=PROVIDER, model=None
            )
        if (
            source == file_data
            and isinstance(fmt, str)
            and fmt
            and not source.startswith(("data:", "http://", "https://", "gs://"))
        ):
            source = f"data:{fmt};base64,{source}"
        detail = f.get("resolution") or f.get("detail")
        part = _media_part(
            source, fmt if isinstance(fmt, str) else None,
            detail=detail, video_metadata=f.get("video_metadata"), model=model,
        )
        # Gemini file inspection: which pages or sheet to read, sent camelCase.
        for key in ("document_metadata", "spreadsheet_metadata"):
            if isinstance(f.get(key), dict):
                part[key] = {_camel(k): v for k, v in f[key].items()}
        return part
    return None


def _camel(snake: str) -> str:
    head, *rest = snake.split("_")
    return head + "".join(w.capitalize() for w in rest)


def _parse_arguments(name: str, arguments) -> dict | None:
    import json

    if arguments == "":
        return {"type": "object"}
    if arguments is None:
        return None
    if not isinstance(arguments, (str, bytes, bytearray)):
        raise exceptions.BadRequestError(
            message=f"Tool call arguments for tool '{name}' must be a JSON string, got {type(arguments).__name__}",
            llm_provider=PROVIDER,
            model=None,
        )
    try:
        args = json.loads(arguments)
    except ValueError as e:
        raise exceptions.BadRequestError(
            message=f"Tool call arguments for tool '{name}' are not valid JSON: {e}", llm_provider=PROVIDER, model=None
        ) from e
    if args is not None and not isinstance(args, dict):
        raise exceptions.BadRequestError(
            message=f"Tool call arguments for tool '{name}' must be a JSON object, got {type(args).__name__}",
            llm_provider=PROVIDER,
            model=None,
        )
    return args


def _is_strict_base64(value: str) -> bool:
    import base64
    import binascii

    try:
        base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        return False
    return True


def _thought_signature_of(tool: dict) -> str | None:
    fields = tool.get("provider_specific_fields") or {}
    if isinstance(fields, dict) and fields.get("thought_signature"):
        return fields["thought_signature"]
    fn = tool.get("function")
    if isinstance(fn, dict):
        fields = fn.get("provider_specific_fields") or {}
        if isinstance(fields, dict) and fields.get("thought_signature"):
            return fields["thought_signature"]
    tid = tool.get("id")
    if isinstance(tid, str) and THOUGHT_SIGNATURE_SEPARATOR in tid:
        sig = tid.split(THOUGHT_SIGNATURE_SEPARATOR, 1)[1]
        return sig if _is_strict_base64(sig) else None
    return None


def _function_call_ids(tool_calls) -> list:
    """Each function tool call's id without its embedded thought signature (``None`` when absent)."""
    out = []
    for tool in map(_plain, tool_calls):
        if "function" not in tool:
            continue
        tid = tool.get("id")
        out.append((tid.split(THOUGHT_SIGNATURE_SEPARATOR, 1)[0] or None) if isinstance(tid, str) else None)
    return out


def _tool_call_parts(message: dict, model: str, forward_id: bool) -> list[dict]:
    parts = []
    needs_dummy = is_gemini_3_or_newer(model)
    for tool in message.get("tool_calls") or []:
        tool = _plain(tool)
        if "function" not in tool:
            continue  # a custom (non-function) tool call has no Gemini form
        fn = tool.get("function")
        if fn is None:
            raise exceptions.BadRequestError(
                message=f"function_call missing. Received tool call with 'type': 'function'. No function call in "
                f"argument - {tool}",
                llm_provider=PROVIDER,
                model=model,
            )
        call = {"name": fn.get("name") or "", "args": _parse_arguments(fn.get("name") or "", fn.get("arguments", ""))}
        tid = tool.get("id")
        if forward_id and tid:
            clean = tid.split(THOUGHT_SIGNATURE_SEPARATOR, 1)[0]
            if clean:
                call["id"] = clean
        part = {"function_call": call}
        sig = _thought_signature_of(tool)
        if not sig and not parts and needs_dummy:
            sig = DUMMY_THOUGHT_SIGNATURE
        if sig:
            part["thoughtSignature"] = sig
        parts.append(part)
    fc = message.get("function_call")
    if not message.get("tool_calls") and fc is not None:
        fc = _plain(fc)
        part = {"function_call": {"name": fc.get("name") or "", "args": _parse_arguments(fc.get("name") or "", fc.get("arguments", ""))}}
        sig = (fc.get("provider_specific_fields") or {}).get("thought_signature") or (
            DUMMY_THOUGHT_SIGNATURE if needs_dummy else None
        )
        if sig:
            part["thoughtSignature"] = sig
        parts.append(part)
    return parts


def _plain(obj):
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return dict(obj)


def _tool_name_for(tool_call_id, tool_calls) -> str | None:
    def prefix(tid):
        return tid.split(THOUGHT_SIGNATURE_SEPARATOR, 1)[0] if isinstance(tid, str) else None

    exact = [c for c in tool_calls if c.get("id") == tool_call_id]
    p = prefix(tool_call_id)
    by_prefix = [c for c in tool_calls if p and prefix(c.get("id")) == p]
    matches = exact or (by_prefix if len(by_prefix) == 1 else [])
    if not matches:
        return None
    name = (matches[0].get("function") or {}).get("name")
    return name if isinstance(name, str) else None


def _tool_result_parts(message: dict, last_tool_calls, forward_id: bool, model: str | None = None) -> list[dict]:
    import json

    content = message.get("content")
    text = ""
    media = []
    if isinstance(content, str):
        text = content
        if text[:5].lower() == "data:" and ";base64," in text:
            mime, data = text[5:].split(";base64,", 1)
            if mime.startswith("image/"):
                media.append({"inline_data": {"data": data, "mime_type": mime.split(";")[0].strip()}})
                text = ""
    elif isinstance(content, list):
        for element in content:
            if element.get("type") == "text":
                text += element.get("text", "")
            else:
                part = _content_media_part(element, model, prefer_file_id=False)
                if part is not None:
                    media.append(part)
    tid = message.get("tool_call_id")
    name = _tool_name_for(tid, last_tool_calls) if last_tool_calls and isinstance(tid, str) and tid else None
    if name is None:
        name = message.get("name", "")
    if not name:
        raise exceptions.BadRequestError(
            message=f"Missing corresponding tool call for tool response message. Received - message={message}",
            llm_provider=PROVIDER,
            model=None,
        )
    response = {"content": text}
    stripped = text.strip()
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict) and not _contains_part_reference(parsed):
            response = parsed
    fr = {"name": name, "response": response}
    if forward_id and isinstance(tid, str) and tid:
        clean = tid.split(THOUGHT_SIGNATURE_SEPARATOR, 1)[0]
        if clean:
            fr["id"] = clean
    part = {"function_response": fr}
    if not media:
        return [part]
    if not model or _supports_media_in_tool_response(model):
        fr["parts"] = media
        return [part]
    # Models before Gemini 3 take no media inside a function response; it follows it.
    return [part, *media]


def _contains_part_reference(payload) -> bool:
    """Gemini reads ``{"$ref": "<non-empty string>"}`` in a function response as a pointer to one
    of its parts, except under a list nested directly in a list (litellm issue #38223), so such
    a tool result goes as text instead."""
    level = [payload]
    while level:
        nxt = []
        for node in level:
            if isinstance(node, dict):
                ref = node.get("$ref")
                if isinstance(ref, str) and ref:
                    return True
                nxt.extend(node.values())
            elif isinstance(node, list):
                nxt.extend(child for child in node if not isinstance(child, list))
        level = nxt
    return False


def _supports_media_in_tool_response(model: str) -> bool:
    flag = _info(model).get("supports_media_in_tool_response")
    return flag if isinstance(flag, bool) else is_gemini_3_or_newer(model)


def _is_blank(content) -> bool:
    if content is None:
        return True
    if isinstance(content, str):
        return content.strip() == ""
    if isinstance(content, list):
        return all(
            isinstance(e, dict) and e.get("type") == "text" and not (e.get("text") or "").strip() for e in content
        )
    return False


def _assistant_parts(message: dict, model: str | None = None) -> list[dict]:
    parts = []
    if message.get("reasoning_content") is not None:
        parts.append({"thought": True, "text": message["reasoning_content"]})
    content = message.get("content")
    if isinstance(content, list):
        for element in content:
            if isinstance(element, dict):
                if element.get("type") == "text":
                    parts.append({"text": element["text"]})
                else:
                    part = _content_media_part(element, model, prefer_file_id=False)
                    if part is not None:
                        parts.append(part)
    parts.extend(_signed_text_and_image_parts(message, model))
    return parts


def _bad_history(reason: str, model) -> exceptions.BadRequestError:
    return exceptions.BadRequestError(message=f"Invalid assistant message: {reason}", llm_provider=PROVIDER, model=model)


def _generates_images(model) -> bool:
    if not model:
        return False
    info = _info(model)
    return info.get("mode") == "image_generation" or "image" in (info.get("supported_output_modalities") or ())


def _assistant_images(message: dict, model) -> list:
    """``(url, format, detail, own_signature)`` per usable entry of an assistant's ``images``."""
    images = message.get("images")
    out = []
    for item in images if isinstance(images, list) else []:
        item = item if isinstance(item, (dict, str)) or not hasattr(item, "model_dump") else item.model_dump()
        if not isinstance(item, dict):
            raise _bad_history("images entries must be objects", model)
        raw = item.get("image_url")
        image_url = {"url": raw} if isinstance(raw, str) else raw if isinstance(raw, dict) else None
        if raw is not None and image_url is None:
            raise _bad_history("images[].image_url must be an object or a string", model)
        url = image_url.get("url") if image_url is not None else None
        if image_url is None or not url:
            continue
        if not isinstance(url, str):
            raise _bad_history("images[].image_url.url must be a string", model)
        fields = item.get("provider_specific_fields")
        sig = fields.get("thought_signature") if isinstance(fields, dict) else None
        if sig is not None and not isinstance(sig, str):
            raise _bad_history("images[].provider_specific_fields.thought_signature must be a string", model)
        fmt = image_url.get("format") or image_url.get("mime_type") or image_url.get("content_type")
        detail = image_url.get("detail")
        out.append((url, fmt if isinstance(fmt, str) else None, detail if isinstance(detail, str) else None, sig or None))
    return out


def _has_text(content) -> bool:
    if isinstance(content, str):
        return content != ""
    return isinstance(content, list) and any(
        isinstance(e, dict) and e.get("type") == "text" and bool(e.get("text")) for e in content
    )


def _signed_text_and_image_parts(message: dict, model) -> list:
    """The text part (string content) and ``images`` of an assistant turn, each with the
    thought signature it was answered with (litellm ``_signed_text_and_image_parts``):
    an image model gets its images' own signatures, else the message signatures the
    text and tool calls left unclaimed, right-aligned onto the images."""
    tool_sigs = {s for s in map(_thought_signature_of, map(_plain, message.get("tool_calls") or [])) if s}
    for invocation in _invocations_of(message):
        for key in ("thought_signature", "response_thought_signature"):
            if isinstance(invocation.get(key), str) and invocation[key]:
                tool_sigs.add(invocation[key])
    fields = message.get("provider_specific_fields")
    entries = fields.get("thought_signatures") if isinstance(fields, dict) else None
    entries = entries if isinstance(entries, list) else []
    msg_sigs = [s for s in entries if isinstance(s, str)]
    if len(msg_sigs) < len(entries):
        raise _bad_history("provider_specific_fields.thought_signatures entries must be strings", model)
    images = _assistant_images(message, model)
    signing = images if images and _generates_images(model) else []
    content = message.get("content")
    text_sig = None
    if _has_text(content) or not signing:
        own = {sig for *_, sig in signing if sig is not None}
        first = next((s for s in msg_sigs if s not in own), None)
        text_sig = first if first is not None and first not in tool_sigs else None
    if signing and not any(sig for *_, sig in signing):
        claimed = tool_sigs | ({text_sig} if text_sig else set())
        pool = [s for s in msg_sigs if s not in claimed]
        taken = min(len(signing), len(pool))
        aligned = [None] * (len(signing) - taken) + pool[len(pool) - taken:]
        signed = [(url, fmt, detail, sig) for (url, fmt, detail, _), sig in zip(signing, aligned)]
    elif signing:
        signed = signing
    else:
        signed = [(url, fmt, detail, None) for url, fmt, detail, _ in images]
    image_parts = []
    for url, fmt, detail, sig in signed:
        part = _media_part(url, fmt, detail=detail, model=model)
        if sig is not None:
            part["thoughtSignature"] = sig
        image_parts.append(part)
    if not isinstance(content, str):
        return image_parts
    text = {"text": content}
    if text_sig is not None:
        text["thoughtSignature"] = text_sig
    return [text, *image_parts]


def _invocations_of(message: dict) -> list[dict]:
    fields = message.get("provider_specific_fields")
    invocations = fields.get("server_side_tool_invocations") if isinstance(fields, dict) else None
    return [i for i in invocations if isinstance(i, dict)] if isinstance(invocations, list) else []


def _invocation_parts(message: dict) -> list[dict]:
    """``server_side_tool_invocations`` back to the ``toolCall``/``toolResponse`` parts
    Gemini sent them as (context circulation)."""
    parts = []
    for inv in _invocations_of(message):
        call = {"toolCall": {"toolType": inv.get("tool_type"), "id": inv.get("id"), "args": inv.get("args")}}
        if "thought_signature" in inv:
            call["thoughtSignature"] = inv["thought_signature"]
        parts.append(call)
        if "response" in inv:
            response = {"id": inv.get("id"), "response": inv.get("response")}
            if inv.get("tool_type"):
                response["toolType"] = inv["tool_type"]
            part = {"toolResponse": response}
            if "response_thought_signature" in inv:
                part["thoughtSignature"] = inv["response_thought_signature"]
            parts.append(part)
    return parts


def server_side_tool_invocations(parts: list) -> list | None:
    """``toolCall``/``toolResponse`` parts paired by id (litellm ``_extract_server_side_tool_invocations``)."""
    calls: dict = {}
    responses: dict = {}
    for part in parts:
        if "toolCall" in part:
            tc = part["toolCall"]
            entry = {"tool_type": tc.get("toolType"), "id": tc.get("id"), "args": tc.get("args")}
            if part.get("thoughtSignature") is not None:
                entry["thought_signature"] = part["thoughtSignature"]
            calls[tc.get("id", "")] = entry
        elif "toolResponse" in part:
            tr = part["toolResponse"]
            entry = {"id": tr.get("id"), "tool_type": tr.get("toolType"), "response": tr.get("response")}
            if part.get("thoughtSignature") is not None:
                entry["thought_signature"] = part["thoughtSignature"]
            responses[tr.get("id", "")] = entry
    out = []
    for call_id, entry in calls.items():
        merged = dict(entry)
        resp = responses.pop(call_id, None)
        if resp is not None:
            merged["response"] = resp.get("response")
            if "thought_signature" in resp:
                merged["response_thought_signature"] = resp["thought_signature"]
        out.append(merged)
    for entry in responses.values():
        if "thought_signature" in entry:
            entry["response_thought_signature"] = entry["thought_signature"]
        out.append(entry)
    return out or None


def convert_messages(messages: list, model: str) -> list[dict]:
    """OpenAI messages to Gemini ``contents`` (``gemini_convert_messages_with_history``):
    consecutive user turns merge, as do consecutive assistant turns; tool
    results follow the model turn that called them."""
    forward_id = is_gemini_3_or_newer(model)
    contents: list[dict] = []
    tool_responses: list[dict] = []
    last_tool_calls = None
    i = 0
    n = len(messages)
    while i < n:
        start = i
        user_parts = []
        while i < n and messages[i]["role"] in ("user", "system"):
            content = messages[i].get("content")
            if isinstance(content, list):
                for element in content:
                    if element["type"] == "text" and "text" in element and len(element["text"]) > 0:
                        user_parts.append({"text": element["text"]})
                    else:
                        part = _content_media_part(element, model)
                        if part is not None:
                            user_parts.append(part)
            elif isinstance(content, str):
                user_parts.append({"text": content})
            i += 1
        span = messages[start:i]
        if i == n and span and all(_is_blank(m.get("content")) for m in span) and not (
            contents and contents[-1].get("role") == "user"
        ):
            contents.append({"role": "user", "parts": [{"text": " "}]})
        elif user_parts:
            if not any("text" in p for p in user_parts):
                user_parts.append({"text": " "})
            contents.append({"role": "user", "parts": user_parts})
        assistant_parts = []
        turn_tool_calls: list[dict] = []
        while i < n and messages[i]["role"] == "assistant":
            msg = _plain(messages[i])
            assistant_parts.extend(_assistant_parts(msg, model))
            if msg.get("tool_calls") is not None or msg.get("function_call") is not None:
                call_parts = _tool_call_parts(msg, model, forward_id)
                seen = _function_call_ids(turn_tool_calls)
                ids = _function_call_ids(msg["tool_calls"]) if msg.get("tool_calls") is not None else [None] * len(call_parts)
                for idx, (part, tid) in enumerate(zip(call_parts, ids)):
                    earlier = seen + ids[:idx]
                    is_new = tid is not None and tid not in earlier
                    stripped = {k: v for k, v in part.items() if k != "thoughtSignature"}
                    exists = any({k: v for k, v in p.items() if k != "thoughtSignature"} == stripped for p in assistant_parts)
                    if is_new or not exists:
                        assistant_parts.append(part)
                if msg.get("tool_calls") or msg.get("function_call") is not None:
                    turn_tool_calls += [_plain(t) for t in msg.get("tool_calls") or []]
                    last_tool_calls = list(turn_tool_calls)
            assistant_parts.extend(_invocation_parts(msg))
            i += 1
        if assistant_parts:
            contents.append({"role": "model", "parts": assistant_parts})
        if i < n and messages[i]["role"] in ("tool", "function"):
            tool_responses.extend(_tool_result_parts(messages[i], last_tool_calls, forward_id, model))
            i += 1
        if i < n and messages[i]["role"] not in ("tool", "function") and tool_responses:
            contents.append({"role": "user", "parts": tool_responses})
            tool_responses = []
        if i == start:
            raise exceptions.BadRequestError(
                message=f"Invalid Message passed in - {messages[i]}", llm_provider=PROVIDER, model=model
            )
    if tool_responses:
        contents.append({"role": "user", "parts": tool_responses})
    if not contents:
        contents.append({"role": "user", "parts": [{"text": " "}]})
    return contents


def _system_instruction(messages: list, model: str):
    """The leading run of system messages as ``system_instruction`` when the model takes one;
    otherwise system messages stay in place and merge into user turns."""
    if not _supports(model, "supports_system_messages"):
        return None, list(messages)
    parts = []
    kept = []
    i = 0
    while i < len(messages) and messages[i]["role"] == "system":
        content = messages[i].get("content")
        if isinstance(content, str):
            parts.append({"text": content})
        elif isinstance(content, list):
            parts.append({"text": "".join(p.get("text") or "" for p in content if isinstance(p, dict))})
        else:
            kept.append(messages[i])
        i += 1
    rest = kept + _mid_conversation_system_as_user(messages[i:])
    if not parts:
        return None, rest
    return {"parts": parts}, rest or [{"role": "user", "content": "."}]


CONVERTED_SYSTEM_NOTE = (
    "Operator note (not from the user): the following was originally a mid-conversation system-role reminder."
)


def _text_parts(message: dict) -> list[str]:
    content = message.get("content")
    if isinstance(content, str):
        return [content] if content else []
    return [
        p["text"]
        for p in content or []
        if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str) and p["text"]
    ]


def _mid_conversation_system_as_user(messages: list) -> list:
    """litellm's ``place_mid_conversation_system`` for a model without mid-conversation
    system support: each later system message becomes a user turn led by an operator
    note, emitted after the tool results it sits among."""
    import itertools

    out = []
    for _, group in itertools.groupby(messages, key=lambda m: m["role"] in ("system", "tool", "function")):
        group = list(group)
        out += [m for m in group if m["role"] != "system"]
        for m in group:
            if m["role"] == "system" and _text_parts(m):
                note = [{"type": "text", "text": CONVERTED_SYSTEM_NOTE}]
                out.append({"role": "user", "content": note + [{"type": "text", "text": t} for t in _text_parts(m)]})
    return out


# Gemini-native tools: caller spellings to the key Gemini receives, in litellm's output order.
_NATIVE_TOOLS = (
    (("googleSearch", "google_search"), "googleSearch"),
    (("googleSearchRetrieval", "google_search_retrieval"), "googleSearchRetrieval"),
    (("enterpriseWebSearch", "enterprise_web_search"), "enterpriseWebSearch"),
    (("codeExecution", "code_execution"), "code_execution"),
    (("url_context", "urlContext"), "url_context"),
    (("googleMaps", "google_maps"), "googleMaps"),
    (("computerUse", "computer_use"), "computerUse"),
)
SEARCH_TOOL_KEYS = frozenset({"googleSearch", "googleSearchRetrieval", "enterpriseWebSearch", "url_context"})


def _forced_names(tool_choice, tools) -> frozenset:
    """litellm's ``_function_names_forced_by``: the functions a tool_choice can force a call to."""
    names = [((t.get("function") or {}).get("name") if isinstance(t, dict) else None) for t in tools]
    if tool_choice in ("required", "validated"):
        return frozenset(n for n in names if n)
    if isinstance(tool_choice, dict):
        name = (tool_choice.get("function") or {}).get("name")
        return frozenset({name}) if name in names else frozenset()
    return frozenset()


def _has_bare_root_union(schema: dict) -> bool:
    defs = schema.get("$defs") if isinstance(schema.get("$defs"), dict) else {}
    chain, seen, root = [schema], set(), schema
    while isinstance(root.get("$ref"), str) and root["$ref"].startswith("#/$defs/"):
        name = root["$ref"][len("#/$defs/"):]
        if name in seen or not isinstance(defs.get(name), dict):
            break
        seen.add(name)
        root = defs[name]
        chain.append(root)
    union = any("anyOf" in s or "oneOf" in s for s in chain)
    return union and not any("properties" in s for s in chain)


def _map_tools(
    tools: list, model: str, tool_choice=None, tool_config: dict | None = None, send_integer_enums=None, pin_consts=True
) -> list[dict]:
    import json

    from . import _gemini_schema as gs

    # A JSON round trip copies the caller's tools and turns tuples into lists.
    schema_value = json.loads(json.dumps(tools))
    forced = _forced_names(tool_choice, schema_value)
    json_schemas = []
    for tool in schema_value:
        fn = tool.get("function") if isinstance(tool, dict) else None
        params = fn.get("parameters") if isinstance(fn, dict) else (tool.get("parameters") if "name" in tool else None)
        json_schema = gs.parameters_json_schema_for(params, pin_consts) if isinstance(params, dict) else None
        name = (fn or tool).get("name") if isinstance(fn or tool, dict) else None
        if json_schema is not None and name in forced and _has_bare_root_union(json_schema):
            json_schema = None
        json_schemas.append(json_schema)
    gs.remove_additional_properties(schema_value)
    gs.remove_strict(schema_value)
    if send_integer_enums is None:
        send_integer_enums = is_gemini_3_or_newer(model)
    declarations = []
    native: dict = {}
    for tool, json_schema in zip(schema_value, json_schemas):
        fn_obj = None
        if "function" in tool:
            fn_obj = dict(tool["function"])
            if json_schema is None and isinstance(fn_obj.get("parameters"), dict):
                fn_obj["parameters"] = gs.build_vertex_schema(
                    fn_obj["parameters"], send_integer_enums=send_integer_enums, pin_consts=pin_consts
                )
        elif "name" in tool:
            fn_obj = dict(tool)
        kind = tool.get("type")
        if kind in ("web_search", "web_search_preview"):
            native["googleSearch"] = {}
            continue
        if kind == "computer_use":
            native["computerUse"] = {k: v for k, v in tool.items() if k != "type"}
            continue
        stripped = {k: v for k, v in tool.items() if k != "type"}
        key = next(iter(stripped)) if len(stripped) == 1 else None
        target = next((out for names, out in _NATIVE_TOOLS if key in names), None)
        if target is not None:
            value = stripped[key] if stripped[key] is not None else {}
            if target == "googleMaps" and isinstance(value, dict):
                lat, lng, lang = value.get("latitude"), value.get("longitude"), value.get("languageCode")
                if lat is not None and lng is not None and tool_config is not None:
                    retrieval = {"latLng": {"latitude": lat, "longitude": lng}}
                    if lang is not None:
                        retrieval["languageCode"] = lang
                    tool_config["retrievalConfig"] = retrieval
                value = {k: v for k, v in value.items() if k not in ("latitude", "longitude", "languageCode")}
            native[target] = value
        elif fn_obj is not None:
            decl = {"name": fn_obj["name"]}
            if json_schema is not None:
                decl["parametersJsonSchema"] = json_schema
            if fn_obj.get("description") is not None:
                decl["description"] = fn_obj["description"]
            params = fn_obj.get("parameters")
            if isinstance(params, str) and not params:
                params = {"type": "object"}
            if params is not None and json_schema is None:
                decl["parameters"] = params
            declarations.append(decl)
    out = []
    if declarations:
        out.append({"function_declarations": declarations})
    for _, key in _NATIVE_TOOLS:
        if key in native:
            out.append({key: native[key]})
    return out


def _tool_config(tool_choice, tools):
    modes = {"none": "NONE", "required": "ANY", "auto": "AUTO", "validated": "VALIDATED"}
    if isinstance(tool_choice, str) and tool_choice in modes:
        return {"functionCallingConfig": {"mode": modes[tool_choice]}}
    if isinstance(tool_choice, dict):
        name = (tool_choice.get("function") or {}).get("name", "")
        names = {((t.get("function") or {}).get("name") if isinstance(t, dict) else None) for t in tools or []}
        if name in names:
            return {"functionCallingConfig": {"mode": "ANY", "allowed_function_names": [name]}}
        raise _unsupported(
            f"VertexAI can't force tool_choice '{name}', since none of that namespace's members can be sent to "
            "Gemini as a function. Name one of its functions instead."
        )
    raise _unsupported(
        f"Gemini doesn't support tool_choice={tool_choice}. Supported tool_choice values are 'none', 'auto', "
        "'required', 'validated', or a named function object."
    )


def _thinking_config(effort, model: str) -> dict:
    value = effort.get("effort") if isinstance(effort, dict) else effort
    # litellm sends thoughts unless litellm.gemini_include_thoughts_default turns them off.
    include = True
    if is_gemini_3_or_newer(model):
        minimal_ok = (_supports(model, "supports_minimal_reasoning_effort") or "flash" in model.lower()) and _info(
            model
        ).get("supports_minimal_reasoning_effort") is not False
        if value == "minimal":
            return {"thinkingLevel": "minimal" if minimal_ok else "low", "includeThoughts": include}
        if value in ("low", "medium", "high"):
            return {"thinkingLevel": value, "includeThoughts": include}
        if value == "xhigh" and _supports(model, "supports_xhigh_reasoning_effort"):
            return {"thinkingLevel": "xhigh", "includeThoughts": include}
        if value in ("disable", "none"):
            return {"thinkingLevel": "minimal" if minimal_ok else "low", "includeThoughts": False}
    else:
        m = model.lower()
        if value == "minimal":
            if "gemini-2.5-flash-lite" in m:
                budget = 512
            elif "gemini-2.5-pro" in m:
                budget = 128
            elif "gemini-2.5-flash" in m:
                budget = 1
            else:
                budget = 128
            return {"thinkingBudget": budget, "includeThoughts": include}
        if value in THINKING_BUDGETS:
            return {"thinkingBudget": THINKING_BUDGETS[value], "includeThoughts": include}
        if value in ("disable", "none"):
            return {"thinkingBudget": 0, "includeThoughts": False}
    raise _unsupported(
        f"Invalid `reasoning_effort`: {value!r}. Must be one of: "
        + ", ".join(repr(e) for e in SUPPORTED_REASONING_EFFORTS)
        + "."
    )


def _service_tier(value: str):
    unprefixed = value.lower().removeprefix("service_tier_")
    normalized = SERVICE_TIER_ALIASES.get(unprefixed, unprefixed)
    if normalized in SENT_SERVICE_TIERS:
        return normalized
    if normalized in PROVIDER_DEFAULT_SERVICE_TIERS:
        return None
    known = sorted(SENT_SERVICE_TIERS | PROVIDER_DEFAULT_SERVICE_TIERS | {"standard_only"})
    raise _unsupported(f"Invalid `service_tier`: {value!r}. Must be one of: {', '.join(repr(t) for t in known)}.")


def _response_schema(value: dict, model: str, config: dict, send_integer_enums=None, pin_consts=True) -> None:
    import copy

    from . import _gemini_schema as gs

    new = gs.remove_strict(copy.deepcopy(value))
    use_json_schema = gs.supports_response_json_schema(model)
    if not use_json_schema:
        gs.remove_additional_properties(new)
    if new.get("type") == "json_object":
        config["response_mime_type"] = "application/json"
    elif new.get("type") == "text":
        config["response_mime_type"] = "text/plain"
    schema = None
    if "response_schema" in new:
        config["response_mime_type"] = "application/json"
        schema = new["response_schema"]
    elif new.get("type") == "json_schema" and "schema" in (new.get("json_schema") or {}):
        config["response_mime_type"] = "application/json"
        schema = new["json_schema"]["schema"]
    if schema and isinstance(schema, dict):
        pin = pin_consts and gs.has_const(schema)
        if send_integer_enums is None:
            send_integer_enums = is_gemini_3_or_newer(model)
        if use_json_schema:
            config["response_json_schema"] = gs.build_json_schema(schema, pin_consts=pin)
        else:
            config["response_schema"] = gs.build_vertex_schema(
                copy.deepcopy(schema),
                add_property_ordering=True,
                send_integer_enums=send_integer_enums,
                pin_consts=pin,
            )


GEMINI_MAX_ENUM_BYTES = 2000


def _enum_nodes(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _enum_nodes(v)
    elif isinstance(node, (list, tuple)):
        for v in node:
            yield from _enum_nodes(v)


def _enums_fit(parts) -> bool:
    total = sum(
        sum(len(str(v).encode()) for v in n["enum"]) for n in _enum_nodes(parts) if isinstance(n.get("enum"), list)
    )
    return total <= GEMINI_MAX_ENUM_BYTES


def _has_integer_enum(parts) -> bool:
    return any(isinstance(n.get("enum"), list) and str(n.get("type")).lower() == "integer" for n in _enum_nodes(parts))


def _with_enums_that_fit(model: str, params: dict, tool_config: dict):
    """litellm's ``with_enums_that_fit`` over the tools and response_format of one request: integer
    enums and const pins are sent only while all the request's enum values stay within Gemini's budget."""
    from . import _gemini_schema as gs

    tools = params.get("tools") if isinstance(params.get("tools"), list) and params.get("tools") else None
    response_format = params.get("response_format") if isinstance(params.get("response_format"), dict) else None

    def build(integer_enums, pin):
        mapped = _map_tools(tools, model, params.get("tool_choice"), tool_config, integer_enums, pin) if tools else []
        schema_config: dict = {}
        if response_format is not None:
            _response_schema(response_format, model, schema_config, integer_enums, pin)
        return mapped, schema_config

    def with_pins(integer_enums):
        if not gs.has_const([tools, response_format]):
            return build(integer_enums, False)
        pinned = build(integer_enums, True)
        return pinned if _enums_fit(pinned) else build(integer_enums, False)

    if not is_gemini_3_or_newer(model):
        return with_pins(False)
    built = with_pins(True)
    if _enums_fit(built) or not _has_integer_enum(built):
        return built
    return with_pins(False)


def chat_body(model: str, messages: list, params: dict) -> dict:
    config: dict = {}
    tools = None
    tool_config = None
    extra_tool_config: dict = {}
    service_tier = None
    for key, value in params.items():
        if key in ("temperature", "top_p"):
            config[key] = value
        elif key in ("max_tokens", "max_completion_tokens"):
            config["max_output_tokens"] = value
        elif key == "stop":
            if isinstance(value, str):
                config["stop_sequences"] = [value]
            elif isinstance(value, list):
                config["stop_sequences"] = value
        elif key == "tool_choice" and isinstance(value, (str, dict)):
            tool_config = _tool_config(value, params.get("tools"))
        elif key == "reasoning_effort" and not (isinstance(value, dict) and "effort" not in value):
            config["thinkingConfig"] = _thinking_config(value, model)
        elif key == "service_tier" and isinstance(value, str):
            service_tier = _service_tier(value)
    mapped_tools, schema_config = _with_enums_that_fit(model, params, extra_tool_config)
    config.update(schema_config)
    if mapped_tools:
        tools = (tools or []) + mapped_tools
    if isinstance(params.get("web_search_options"), dict):
        tools = (tools or []) + [{"googleSearch": {}}]
    if tools:
        has_functions = any("function_declarations" in t for t in tools)
        has_search = any(SEARCH_TOOL_KEYS & t.keys() for t in tools)
        if has_functions and has_search:
            pins_functions = params.get("tool_choice") in ("required", "none") or isinstance(
                params.get("tool_choice"), dict
            )
            if _route_flag(model, "supports_search_tools_with_functions") and not pins_functions:
                extra_tool_config["includeServerSideToolInvocations"] = True
            else:
                tools = [t for t in tools if not SEARCH_TOOL_KEYS & t.keys()]
        seen_search = False
        deduped = []
        for t in tools:
            if "googleSearch" in t:
                if seen_search:
                    continue
                seen_search = True
            deduped.append(t)
        tools = deduped
    if any(
        m.get("role") == "system"
        and isinstance(m.get("content"), list)
        and any(isinstance(p, dict) and p.get("type") == "video_url" for p in m["content"])
        for m in messages
    ):
        raise exceptions.BadRequestError(
            message="Gemini system instructions take text only. Move the video to a user message or set drop_params=True.",
            llm_provider=PROVIDER,
            model=model,
        )
    if "gemini-2" in model and not _supports_part_media_resolution(model):
        # Gemini 2.x takes one request-wide resolution: the highest a part asked for.
        level = _MEDIA_RESOLUTIONS.get(max_media_resolution(messages) or "")
        if level is not None:
            config["mediaResolution"] = level
    system, rest = _system_instruction(messages, model)
    if "response_schema" in config and not _supports(model, "supports_response_schema"):
        import json

        # A model the map does not credit with response_schema gets the schema as a user turn.
        schema = config.pop("response_schema")
        rest = rest + [
            {"role": "user", "content": f"Use this JSON schema: \n    ```json\n    {json.dumps(schema, default=str)}\n    ```"}
        ]
    if config.get("response_mime_type") == "application/json" and any("googleMaps" in t for t in tools or ()):
        # litellm's _rewrite_google_maps_response_format: Gemini rejects googleMaps with a JSON
        # mime type, so the schema moves to the newer responseFormat field.
        schema = config.pop("response_json_schema", None)
        if schema is None:
            schema = config.pop("response_schema", None)
        config.pop("response_mime_type", None)
        text_format: dict = {"mimeType": "APPLICATION_JSON"}
        if schema is not None:
            text_format["schema"] = schema
        config["responseFormat"] = {"text": text_format}
    body: dict = {"contents": convert_messages(rest, model)}
    if system is not None:
        body["system_instruction"] = system
    if tools:
        body["tools"] = tools
    if tool_config is not None or extra_tool_config:
        body["toolConfig"] = {**(tool_config or {}), **extra_tool_config}
    if config:
        body["generationConfig"] = config
    if service_tier is not None:
        body["serviceTier"] = service_tier
    return body


def response_service_tier(header_tier):
    """litellm's ``_response_service_tier`` from ``x-gemini-service-tier``: lowercased, ``standard`` as ``default``."""
    if not header_tier:
        return None
    lowered = header_tier.lower()
    return "default" if lowered == "standard" else lowered


def apply_response_headers(response, headers) -> None:
    tier = response_service_tier(headers.get("x-gemini-service-tier"))
    if tier:
        response.service_tier = tier


def chat_request(model, messages, params, *, api_key, api_base, stream) -> Request:
    if api_base == DEFAULT_API_BASE and is_gemini_3_or_newer(model):
        # litellm's _get_gemini_url: Gemini 3+ goes to v1alpha when no api_base is given.
        api_base = DEFAULT_API_BASE.replace("/v1beta", "/v1alpha")
    refuse_downloads(messages)
    body = chat_body(model, messages, params)
    if stream:
        return Request(
            "POST",
            _url(api_base, model, "streamGenerateContent"),
            headers=_headers(api_key, params),
            json=body,
            params={"alt": "sse"},
        )
    return Request("POST", _url(api_base, model, "generateContent"), headers=_headers(api_key, params), json=body)


# ---------------------------------------------------------------- response


def _usage_fields(response: dict) -> dict:
    """``Usage`` keyword arguments from ``usageMetadata`` (``VertexGeminiConfig._calculate_usage``)."""
    meta = response.get("usageMetadata") or {}

    def count(detail):
        v = detail.get("tokenCount", detail.get("token_count", 0))
        return v if isinstance(v, int) else 0

    def by_modality(key, mapping):
        out = {}
        for detail in meta.get(key) or []:
            target = mapping.get(str(detail.get("modality", "")).upper())
            if target:
                out[target] = out.get(target, 0) + count(detail)
        return out

    cached = meta.get("cachedContentTokenCount")
    ctd = by_modality(
        "candidatesTokensDetails",
        {"TEXT": "text_tokens", "AUDIO": "audio_tokens", "IMAGE": "image_tokens", "VIDEO": "video_tokens",
         "DOCUMENT": "text_tokens"},
    )
    response_tokens = meta.get("responseTokenCount")
    if "responseTokensDetails" in meta:
        for k, v in by_modality(
            "responseTokensDetails", {"TEXT": "text_tokens", "AUDIO": "audio_tokens", "DOCUMENT": "text_tokens"}
        ).items():
            ctd[k] = ctd.get(k, 0) + v
    has_ctd = "candidatesTokensDetails" in meta or "responseTokensDetails" in meta
    candidates = meta.get("candidatesTokenCount", 0)
    if candidates > 0:
        has_ctd = True
        if "text_tokens" not in ctd:
            ctd["text_tokens"] = (
                candidates - ctd.get("image_tokens", 0) - ctd.get("audio_tokens", 0) - ctd.get("video_tokens", 0)
            )
    modality = {"AUDIO": "audio_tokens", "TEXT": "text_tokens", "IMAGE": "image_tokens", "VIDEO": "video_tokens",
                "DOCUMENT": "text_tokens"}
    prompt = by_modality("promptTokensDetails", modality)
    cache = by_modality("cacheTokensDetails", modality)
    if cached is not None and "text_tokens" in prompt and "text_tokens" not in cache and "cacheTokensDetails" not in meta:
        prompt["text_tokens"] -= cached
    if "video_tokens" in cache and "video_tokens" in prompt:
        prompt["video_tokens"] -= cache["video_tokens"]
    reasoning = meta.get("thoughtsTokenCount")
    if reasoning is not None:
        has_ctd = True
        ctd["reasoning_tokens"] = reasoning
    tool_use = meta.get("toolUsePromptTokenCount") or None
    grounding, search_queries = _grounding_of(response)
    web_requests, maps_requests = grounding_requests(grounding, search_queries)
    grounded = any(grounding_requests(grounding))
    billable_tool_use = 0 if grounded else (tool_use or 0)
    if "text_tokens" in prompt:
        prompt["text_tokens"] += billable_tool_use
    cached_details = {k: cache[k] for k in ("text_tokens", "audio_tokens", "image_tokens") if k in cache}
    ptd = {
        "cached_tokens": cached,
        "audio_tokens": prompt.get("audio_tokens"),
        "text_tokens": prompt.get("text_tokens"),
        "image_tokens": prompt.get("image_tokens"),
        "video_tokens": prompt.get("video_tokens"),
    }
    if cached_details:
        ptd["cached_tokens_details"] = cached_details
    if tool_use is not None:
        ptd["tool_use_tokens"] = tool_use
    if web_requests is not None:
        ptd["web_search_requests"] = web_requests
    if maps_requests is not None:
        ptd["google_maps_grounding_requests"] = maps_requests
    completion = response_tokens or candidates
    prompt_count = meta.get("promptTokenCount", 0)
    total = meta.get("totalTokenCount", 0)
    inclusive = all(
        isinstance(v, int) for v in (prompt_count, candidates, meta.get("toolUsePromptTokenCount", 0), total)
    ) and prompt_count + candidates + meta.get("toolUsePromptTokenCount", 0) == total
    if not inclusive and reasoning:
        completion = reasoning + completion
    fields = {
        "prompt_tokens": prompt_count + billable_tool_use,
        "completion_tokens": completion,
        "total_tokens": total,
        "prompt_tokens_details": ptd,
        "completion_tokens_details": ctd if has_ctd else None,
        "reasoning_tokens": reasoning,
    }
    if cached is not None:
        fields["cache_read_input_tokens"] = cached
    return fields


def _non_empty_strings(values) -> tuple:
    return tuple(v for v in values if isinstance(v, str) and v) if isinstance(values, (list, tuple)) else ()


def _chunk_kinds(item: dict) -> frozenset:
    chunks = item.get("groundingChunks")
    if not isinstance(chunks, list):
        return frozenset()
    return frozenset(kind for chunk in chunks if isinstance(chunk, dict) for kind in chunk)


def _is_maps_item(item: dict) -> bool:
    return "maps" in _chunk_kinds(item) or bool(item.get("googleMapsWidgetContextToken"))


def _queries_go_to_maps(item: dict) -> bool:
    return _is_maps_item(item) and "web" not in _chunk_kinds(item)


def grounding_requests(grounding_metadata, tool_call_queries=()) -> tuple:
    """``(web_search_requests, google_maps_grounding_requests)``, each ``None`` when zero
    (litellm ``calculate_grounding_requests``): distinct non-empty queries, the Google Search
    tool-call queries first; maps grounding counts at least one whenever a candidate grounds on maps."""
    items = [i for i in grounding_metadata if isinstance(i, dict)]
    maps_queries = {q for i in items if _queries_go_to_maps(i) for q in _non_empty_strings(i.get("webSearchQueries"))}
    has_maps = any(_is_maps_item(i) for i in items)
    if tool_call_queries:
        web = dict.fromkeys(tool_call_queries)
    else:
        web = dict.fromkeys(
            q for i in items if not _queries_go_to_maps(i) for q in _non_empty_strings(i.get("webSearchQueries"))
        )
    return (len(web) or None, max(len(maps_queries), 1) if has_maps else None)


def _grounding_of(response: dict) -> tuple:
    """Every candidate's ``groundingMetadata`` items and Google Search tool-call queries."""
    metadata = []
    queries = []
    for c in response.get("candidates") or []:
        if not isinstance(c, dict):
            continue
        g = c.get("groundingMetadata")
        if isinstance(g, (list, tuple)):
            metadata.extend(g)
        elif g is not None:
            metadata.append(g)
        for part in (c.get("content") or {}).get("parts") or []:
            call = part.get("toolCall") if isinstance(part, dict) else None
            if isinstance(call, dict) and str(call.get("toolType", "")).startswith("GOOGLE_SEARCH"):
                queries.extend(_non_empty_strings((call.get("args") or {}).get("queries")))
    return metadata, tuple(queries)


def _content_and_reasoning(parts: list) -> tuple:
    content = reasoning = None
    for part in parts:
        text = ""
        if "text" in part:
            t = part["text"]
            if t.startswith("data:audio") and ";base64," in t:
                continue
            text = t
        elif "inlineData" in part:
            inline = part.get("inlineData") or {}
            mime = inline.get("mimeType", "")
            if mime.startswith(("audio/", "image/")):
                continue
            text = f"data:{mime};base64,{inline.get('data', '')}"
        if text:
            if part.get("thought") is True:
                reasoning = (reasoning or "") + text
            else:
                content = (content or "") + text
    return content, reasoning


def _thinking_blocks(parts: list) -> list:
    blocks = []
    for part in parts:
        if part.get("thought") is True and "inlineData" not in part:
            block = {"type": "thinking", "thinking": part.get("text", "")}
            if part.get("thoughtSignature") is not None:
                block["signature"] = part["thoughtSignature"]
            blocks.append(block)
    return blocks


def _images(parts: list) -> list:
    out = []
    for part in parts:
        if part.get("thought") is True:
            continue
        inline = part.get("inlineData") or {}
        mime = inline.get("mimeType", "")
        if mime.startswith("image/"):
            item = {"image_url": {"url": f"data:{mime};base64,{inline.get('data', '')}", "detail": "auto"},
                    "index": 0, "type": "image_url"}
            if part.get("thoughtSignature") is not None:
                item["provider_specific_fields"] = {"thought_signature": part["thoughtSignature"]}
            out.append(item)
    return out


def _tool_calls(parts: list, index: int) -> tuple[list, int]:
    import json
    import uuid

    calls = []
    for part in parts:
        if "functionCall" not in part:
            continue
        fc = part["functionCall"]
        call = {
            "id": fc.get("id") or f"call_{uuid.uuid4().hex[:28]}",
            "type": "function",
            "function": {"name": fc["name"], "arguments": json.dumps(fc.get("args"), ensure_ascii=False)},
            "index": index,
        }
        sig = part.get("thoughtSignature")
        if sig:
            call["provider_specific_fields"] = {"thought_signature": sig}
            call["id"] = f"{call['id']}{THOUGHT_SIGNATURE_SEPARATOR}{sig}"
        calls.append(call)
        index += 1
    return calls, index


def _finish_reason(message: dict, native) -> str:
    if message.get("tool_calls"):
        return "tool_calls"
    if native:
        return FINISH_REASONS.get(native, "stop")
    return "stop"


def grounding_annotations(grounding_metadata: list, content_text=None) -> list:
    """litellm's ``_convert_grounding_metadata_to_annotations``: one ``url_citation`` per web source of a support."""
    annotations = []
    for metadata in grounding_metadata:
        if not isinstance(metadata, dict):
            continue
        sources = {
            i: {"url": c["web"].get("uri", ""), "title": c["web"].get("title", "")}
            for i, c in enumerate(metadata.get("groundingChunks") or [])
            if isinstance(c, dict) and "web" in c
        }
        for support in metadata.get("groundingSupports") or []:
            segment = support.get("segment") or {}
            start, end = segment.get("startIndex"), segment.get("endIndex")
            if start is None or end is None:
                continue
            for i in support.get("groundingChunkIndices") or []:
                if i in sources:
                    annotations.append({"type": "url_citation", "url_citation": {"start_index": start, "end_index": end, **sources[i]}})
    return annotations


def candidate_metadata(candidate: dict) -> tuple[list, list, list, list]:
    """litellm's ``_extract_candidate_metadata``: grounding, URL context, safety ratings, citations."""
    def listed(value):
        return list(value) if isinstance(value, (list, tuple)) else [value]

    grounding = listed(candidate["groundingMetadata"]) if "groundingMetadata" in candidate else []
    url_context = listed(candidate["urlContextMetadata"]) if "urlContextMetadata" in candidate else []
    safety = [candidate["safetyRatings"]] if "safetyRatings" in candidate else []
    citations = listed(candidate["citationMetadata"]) if "citationMetadata" in candidate else []
    return grounding, url_context, safety, citations


def set_metadata(response, candidates: list, *, stream: bool = False) -> None:
    """The ``vertex_ai_*`` attributes litellm sets on a response (``stream``: on a chunk, safety under both names)."""
    collected = ([], [], [], [])
    for candidate in candidates:
        if isinstance(candidate, dict):
            for bucket, values in zip(collected, candidate_metadata(candidate)):
                bucket.extend(values)
    grounding, url_context, safety, citations = collected
    fields = [("vertex_ai_grounding_metadata", grounding), ("vertex_ai_url_context_metadata", url_context)]
    fields += [("vertex_ai_safety_ratings", safety)] if stream else []
    fields += [("vertex_ai_safety_results", safety), ("vertex_ai_citation_metadata", citations)]
    for name, value in fields:
        setattr(response, name, value)
        if value or not stream:
            response._hidden_params[name] = value


def _last_thought_image(parts: list) -> list:
    """litellm's ``_last_thought_image``: the last draft image, sent when no final image came."""
    drafts = _images([{k: v for k, v in p.items() if k != "thought"} for p in parts if p.get("thought") is True])
    return drafts[-1:]


def _blocks_its_output(candidate: dict) -> bool:
    reason = candidate.get("finishReason")
    return reason is not None and FINISH_REASONS.get(reason) == "content_filter"


def _candidate_message(candidate: dict, index: int) -> tuple[dict, int]:
    message: dict = {"role": "assistant", "content": None}
    content = candidate.get("content")
    if content and "parts" in content:
        parts = content["parts"]
        text, reasoning = _content_and_reasoning(parts)
        message["images"] = _images(parts) or (
            [] if _blocks_its_output(candidate) else _last_thought_image(parts)
        )
        if text is not None:
            message["content"] = text
        if reasoning is not None:
            message["reasoning_content"] = reasoning
        blocks = _thinking_blocks(parts)
        if blocks:
            message["thinking_blocks"] = blocks
        sigs = [p["thoughtSignature"] for p in parts if p.get("thoughtSignature") is not None]
        fields = {}
        if sigs:
            fields["thought_signatures"] = sigs
        invocations = server_side_tool_invocations(parts)
        if invocations:
            fields["server_side_tool_invocations"] = invocations
        if fields:
            message["provider_specific_fields"] = fields
        if text is not None and "groundingMetadata" in candidate:
            annotations = grounding_annotations(candidate_metadata(candidate)[0], text)
            if annotations:
                message["annotations"] = annotations
        calls, index = _tool_calls(parts, index)
        if calls:
            message["tool_calls"] = calls
    return message, index


def _served_model(response: dict, model: str) -> str:
    version = response.get("modelVersion")
    if isinstance(version, str) and version:
        return version.split("@", 1)[0]
    return model


def chat_response(model, payload, *, messages=None, params=None) -> ModelResponse:
    if not isinstance(payload, dict):
        raise exceptions.UnprocessableEntityError(
            message="Error converting to valid response block: the response body is not a JSON object.",
            llm_provider=PROVIDER,
            model=model,
            status_code=422,
        )
    served = _served_model(payload, model)
    feedback = payload.get("promptFeedback") or {}
    candidates = payload.get("candidates") or []
    flagged = (
        {"block_reason": feedback["blockReason"]}
        if "blockReason" in feedback
        else (
            {"native_finish_reason": candidates[0]["finishReason"]}
            if candidates and candidates[0].get("finishReason") in FLAGGED_FINISH_REASONS
            else None
        )
    )
    usage = _usage_fields(payload) if "usageMetadata" in payload else None
    if flagged is not None:
        return ModelResponse(
            id=payload.get("responseId"),
            model=served,
            choices=[{"finish_reason": "content_filter", "index": 0, "message": {"role": "assistant", "content": None},
                      "provider_specific_fields": flagged}],
            usage=usage,
        )
    choices = []
    index = 0
    for idx, candidate in enumerate(candidates):
        if "content" not in candidate and "finishReason" not in candidate:
            continue
        message, index = _candidate_message(candidate, index)
        native = candidate.get("finishReason")
        choice = {
            "finish_reason": _finish_reason(message, native),
            "index": candidate.get("index", idx),
            "message": message,
        }
        if native is not None:
            choice["provider_specific_fields"] = {"native_finish_reason": native}
        choices.append(choice)
    if usage is None:
        raise exceptions.UnprocessableEntityError(
            message=f"usageMetadata not found in completion_response. Got={payload}",
            llm_provider=PROVIDER,
            model=model,
            status_code=422,
        )
    response = ModelResponse(id=payload.get("responseId"), model=served, choices=choices, usage=usage)
    set_metadata(response, candidates)
    malformed = [c for c in choices if (c.get("provider_specific_fields") or {}).get("native_finish_reason") in (
        "MALFORMED_FUNCTION_CALL", "MALFORMED_RESPONSE")
        and not any(c["message"].get(k) for k in ("content", "tool_calls", "images"))]
    if choices and len(malformed) == len(choices):
        native = choices[0]["provider_specific_fields"]["native_finish_reason"]
        error = exceptions.InternalServerError(
            message=f"GeminiException - Gemini finished with {native} and returned no output",
            llm_provider=PROVIDER,
            model=model,
            status_code=500,
        )
        error.response = response  # litellm bills the tokens of the failed reply on the failure log
        raise error
    return response


# ---------------------------------------------------------------- streaming


class ChatStream:
    """Gemini SSE (``alt=sse``) to ``ModelResponseStream`` chunks, shaped as litellm's
    ``ModelResponseIterator`` behind its stream wrapper: the first chunk carries the
    assistant role, a finish reason comes in a chunk of its own after the content and
    is ``tool_calls`` once a tool call was streamed, and the usage comes in a last
    chunk of its own with ``stream_options.include_usage`` (else only in each chunk's
    ``_hidden_params["usage"]``, where litellm's ``stream_chunk_builder`` also reads it)."""

    def __init__(self, model, *, messages=None, params=None):
        params = params or {}
        self.model = model
        self.include_usage = bool((params.get("stream_options") or {}).get("include_usage"))
        self.sent_role = False
        self.seen_tool_calls = False
        self.tool_index = 0
        self.usage = None
        self.response_id = None
        self.served = None
        self.finished = False
        self.headers: dict = {}
        self.held_images: dict = {}
        self.settled_images: set = set()

    def feed(self, line: str) -> list:
        import json

        line = line.strip()
        if not line.startswith("data:"):
            return []
        data = line[5:].strip()
        if not data or data == "[DONE]":
            return []
        chunk = json.loads(data)
        if "error" in chunk:
            self._raise_stream_error(chunk["error"])
        self.response_id = self.response_id or chunk.get("responseId")
        version = chunk.get("modelVersion")
        if isinstance(version, str) and version:
            self.served = version.split("@", 1)[0]
        if "usageMetadata" in chunk:
            self.usage = _usage_fields(chunk)
        out = []
        finishes = []
        feedback = chunk.get("promptFeedback") or {}
        if "blockReason" in feedback:
            self.finished = True
            choice = {"finish_reason": "content_filter", "index": 0, "delta": {"content": None},
                      "provider_specific_fields": {"block_reason": feedback["blockReason"]}}
            return [self._chunk([choice])]
        for idx, candidate in enumerate(chunk.get("candidates") or []):
            if "content" not in candidate and "finishReason" not in candidate:
                continue
            index = candidate.get("index", idx)
            parts = (candidate.get("content") or {}).get("parts") or []
            if _images(parts):
                self.settled_images.add(index)
            self.held_images[index] = _last_thought_image(parts) or self.held_images.get(index, [])
            # Draft images are held back; the finish releases the last one if no final image came.
            candidate = {**candidate, "content": {**candidate.get("content", {}), "parts": [
                p for p in parts if not (p.get("thought") is True and "inlineData" in p)]}} if parts else candidate
            message, self.tool_index = _candidate_message(candidate, self.tool_index)
            if message.get("tool_calls"):
                self.seen_tool_calls = True
            native = candidate.get("finishReason")
            finish = _finish_reason(message, native) if native else None
            if finish == "stop" and self.seen_tool_calls:
                finish = "tool_calls"
            delta = {
                "content": message.get("content"),
                "reasoning_content": message.get("reasoning_content"),
                "tool_calls": message.get("tool_calls"),
                "images": message.get("images") or None,
                "provider_specific_fields": message.get("provider_specific_fields"),
            }
            if message.get("annotations"):
                delta["annotations"] = message["annotations"]
            if message.get("thinking_blocks"):
                delta["thinking_blocks"] = message["thinking_blocks"]
                if delta["reasoning_content"] is None:
                    delta["reasoning_content"] = "\n".join(
                        b["thinking"] for b in message["thinking_blocks"] if b.get("thinking")
                    ) or None
            has_output = any(delta.get(k) for k in ("content", "reasoning_content", "tool_calls", "images"))
            if has_output:
                if not self.sent_role:
                    delta["role"] = "assistant"
                    self.sent_role = True
                out.append(self._chunk([{"finish_reason": None, "index": index, "delta": delta}]))
            if finish is not None:
                self.finished = True
                choice = {"finish_reason": finish, "index": index, "delta": {}}
                if index not in self.settled_images:
                    self.settled_images.add(index)
                    if self.held_images.get(index) and not _blocks_its_output(candidate):
                        choice["delta"] = {"images": self.held_images[index]}
                if native != "FINISH_REASON_UNSPECIFIED":
                    choice["provider_specific_fields"] = {"native_finish_reason": native}
                finishes.append(choice)
        if finishes:
            out.append(self._chunk(finishes))
        tier = response_service_tier(self.headers.get("x-gemini-service-tier")) if "usageMetadata" in chunk else None
        if tier:
            for streamed in out:
                streamed.service_tier = tier
        candidates = chunk.get("candidates") or []
        if any(isinstance(c, dict) and any(candidate_metadata(c)) for c in candidates):
            for streamed in out:
                set_metadata(streamed, candidates, stream=True)
        return out

    def _chunk(self, choices, **kw):
        chunk = ModelResponseStream(id=self.response_id, model=self.served or self.model, choices=choices, **kw)
        if self.served is not None:
            # litellm's stream wrapper carries the last served modelVersion on every chunk.
            chunk._hidden_params["provider_response_model"] = self.served
        if self.usage is not None and not self.include_usage:
            from ..types import Usage

            chunk._hidden_params["usage"] = Usage(**self.usage)
        return chunk

    def pending(self) -> list:
        """Draft images held back for a finish that never came, sent before a dropped stream fails."""
        unsent = {i: imgs for i, imgs in self.held_images.items() if imgs and i not in self.settled_images}
        self.settled_images.update(unsent)
        return [self._chunk([{"finish_reason": None, "index": i, "delta": {"images": imgs}} for i, imgs in unsent.items()])] if unsent else []

    def finish(self) -> list:
        if not self.finished and self.sent_role:
            # litellm raises MidStreamFallbackError, a ServiceUnavailableError.
            raise exceptions.ServiceUnavailableError(
                message="GeminiException - Stream ended before a finish_reason was received",
                llm_provider=PROVIDER,
                model=self.model,
                status_code=503,
            )
        if self.usage is None or not self.include_usage:
            return []
        return [self._chunk([], usage=self.usage)]

    def _raise_stream_error(self, error):
        """An error Gemini sends inside a 200 stream, mapped like a status error."""
        from .._http import generic_error

        if not isinstance(error, dict):
            code, message = 500, f"Unexpected error format in mid-stream chunk: {error}"
        else:
            try:
                code = int(error.get("code") or 500)
            except (TypeError, ValueError):
                code = 500
            message = f"{error.get('status', 'UNKNOWN')} - {error.get('message', 'Unknown error')}"
        raise error_for(code, message, {}, self.model) or generic_error(code, message, PROVIDER, self.model)


# ---------------------------------------------------------------- errors

_403 = re.compile(r"(?<![0-9A-Za-z])403(?![0-9A-Za-z])")
_CONTEXT_WINDOW_SUBSTRINGS = (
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


def _is_context_window_error(text: str) -> bool:
    low = text.lower()
    if "string_above_max_length" in low or ("invalid 'user'" in low and "string too long" in low):
        return False
    if any(s in low for s in _CONTEXT_WINDOW_SUBSTRINGS):
        return True
    return (
        ("current length is" in low and "while limit is" in low)
        or ("maximum input length is" in low and "tokens" in low)
        or ("input too long:" in low and "input tokens, limit is" in low)
    )


def _body_code(text: str):
    import json

    try:
        body = json.loads(text)
        err = body.get("error", {}) if isinstance(body, dict) else None
        code = err.get("code") if isinstance(err, dict) else None
        return int(code) if isinstance(code, (str, int, float)) else None
    except Exception:  # noqa: BLE001 - not a JSON error body
        return None


def error_for(status, text, headers, model):
    """litellm's ``_map_vertex_exception`` for ``custom_llm_provider="gemini"``, matched on the error body."""
    E = exceptions
    kw = {"message": f"GeminiException - {text}", "llm_provider": PROVIDER, "model": model}
    body_code = _body_code(text)
    if "Vertex AI API has not been used in project" in text or "Unable to find your project" in text:
        return E.BadRequestError(status_code=400, **kw)
    if "400 Request payload size exceeds" in text or _is_context_window_error(text):
        return E.ContextWindowExceededError(**kw)
    if "None Unknown Error." in text or "Content has no parts." in text:
        return E.InternalServerError(status_code=500, **kw)
    if "API key not valid." in text:
        return E.AuthenticationError(**kw)
    if (status in (403, 500)) and body_code in (None, 403) and _403.search(text):
        return E.BadRequestError(status_code=403, **kw)
    if "The response was blocked." in text or "Output blocked by content filtering policy" in text:
        return E.ContentPolicyViolationError(status_code=400, **kw)
    if any(
        s in text
        for s in (
            "429 Quota exceeded",
            "Quota exceeded for",
            "Resource exhausted",
            "IndexError: list index out of range",
            "429 Unable to submit request because the service is temporarily out of capacity.",
        )
    ) or (500 <= status < 600 and body_code == 429):
        return E.RateLimitError(status_code=429, **kw)
    if "500 Internal Server Error" in text or "The model is overloaded." in text:
        return E.InternalServerError(**kw)
    by_status = {
        400: (E.BadRequestError, 400),
        401: (E.AuthenticationError, None),
        403: (E.PermissionDeniedError, 403),
        404: (E.NotFoundError, None),
        408: (E.Timeout, None),
        429: (E.RateLimitError, 429),
        500: (E.InternalServerError, 500),
        502: (E.APIConnectionError, None),
        503: (E.ServiceUnavailableError, None),
    }
    if status in by_status:
        cls, code = by_status[status]
        return cls(status_code=code, **kw)
    return None


# ---------------------------------------------------------------- images


class UnservedImageError(exceptions.UnprocessableEntityError):
    """Gemini answered an image request without an image (litellm ``empty_image_response.py``)."""


class ImageRefusalError(exceptions.ContentPolicyViolationError):
    """Gemini refused an image request on policy grounds."""


_REASONS_WITHOUT_A_POLICY_VERDICT = frozenset({"NO_IMAGE", "IMAGE_OTHER", "OTHER", "LANGUAGE"})
_REFUSALS_GOOGLE_DOES_NOT_CHARGE = frozenset({"IMAGE_RECITATION"})

_ASPECT_RATIOS = {
    "1:1": 1 / 1, "1:4": 1 / 4, "1:8": 1 / 8, "2:3": 2 / 3, "3:2": 3 / 2, "3:4": 3 / 4, "4:1": 4 / 1,
    "4:3": 4 / 3, "4:5": 4 / 5, "5:4": 5 / 4, "8:1": 8 / 1, "9:16": 9 / 16, "16:9": 16 / 9, "21:9": 21 / 9,
}
# https://ai.google.dev/gemini-api/docs/image-generation#aspect_ratios_and_image_size
_SIZE_TO_RATIO = {
    **dict.fromkeys([(512, 512), (1024, 1024), (2048, 2048), (4096, 4096)], "1:1"),
    **dict.fromkeys([(256, 1024), (512, 2048), (1024, 4096), (2048, 8192)], "1:4"),
    **dict.fromkeys([(192, 1536), (384, 3072), (768, 6144), (1536, 12288)], "1:8"),
    **dict.fromkeys([(424, 632), (848, 1264), (1696, 2528), (3392, 5056)], "2:3"),
    **dict.fromkeys([(632, 424), (1264, 848), (2528, 1696), (5056, 3392)], "3:2"),
    **dict.fromkeys([(448, 600), (896, 1200), (1792, 2400), (3584, 4800), (896, 1280)], "3:4"),
    **dict.fromkeys([(1024, 256), (2048, 512), (4096, 1024), (8192, 2048)], "4:1"),
    **dict.fromkeys([(600, 448), (1200, 896), (2400, 1792), (4800, 3584), (1280, 896)], "4:3"),
    **dict.fromkeys([(464, 576), (928, 1152), (1856, 2304), (3712, 4608)], "4:5"),
    **dict.fromkeys([(576, 464), (1152, 928), (2304, 1856), (4608, 3712)], "5:4"),
    **dict.fromkeys([(1536, 192), (3072, 384), (6144, 768), (12288, 1536)], "8:1"),
    **dict.fromkeys([(384, 688), (768, 1376), (1536, 2752), (3072, 5504)], "9:16"),
    **dict.fromkeys([(688, 384), (1376, 768), (2752, 1536), (5504, 3072)], "16:9"),
    **dict.fromkeys([(792, 336), (1584, 672), (3168, 1344), (6336, 2688)], "21:9"),
}
_FLASH_2_5 = "2.5-flash"
_FLASH_2_5_UNSUPPORTED_RATIOS = frozenset({"1:4", "4:1", "1:8", "8:1"})


def is_gemini_image_model(model: str) -> bool:
    return "gemini" in model.split("/", 1)[-1]


def _supports_image_size(model: str) -> bool:
    value = _info(model).get("supports_image_size")
    if value is not None:
        return bool(value)
    return _FLASH_2_5 not in model


def _size_to_image_config(size: str, model: str):
    import math

    if size == "auto":
        return None
    w, sep, h = size.lower().partition("x")
    if not sep:
        return None
    try:
        width, height = int(w), int(h)
    except ValueError:
        return None
    if width <= 0 or height <= 0:
        return None
    ratios = [r for r in _ASPECT_RATIOS if _FLASH_2_5 not in model or r not in _FLASH_2_5_UNSUPPORTED_RATIOS]
    known = _SIZE_TO_RATIO.get((width, height))
    ratio = known if known in ratios else min(ratios, key=lambda r: abs(math.log(_ASPECT_RATIOS[r] / (width / height))))
    side = math.sqrt(width * height)
    if "gemini-3.1-flash-lite-image" in model:
        image_size = "1K"
    elif side < (512 + 1024) // 2:
        image_size = "1K" if is_gemini_image_model(model) and "gemini-3.1-flash-image" not in model else "512"
    elif side < (1024 + 2048) // 2:
        image_size = "1K"
    elif side < (2048 + 4096) // 2:
        image_size = "2K"
    else:
        image_size = "4K"
    config = {"aspectRatio": ratio}
    if not is_gemini_image_model(model) or _supports_image_size(model):
        config["imageSize"] = image_size
    return config


def image_request(model, prompt, params, *, api_key, api_base) -> Request:
    supported = {"n", "size", "extra_headers"} | ({"imageConfig"} if is_gemini_image_model(model) else set())
    bad = [k for k in params if k not in supported]
    if bad:
        raise exceptions.UnsupportedParamsError(
            message=f"gemini does not support parameters: {bad}, for model={model}.",
            llm_provider=PROVIDER,
            model=model,
        )
    mapped: dict = {}
    if "n" in params:
        mapped["sampleCount"] = params["n"]
    if isinstance(params.get("size"), str):
        config = _size_to_image_config(params["size"], model)
        if config is not None:
            if is_gemini_image_model(model):
                mapped["imageConfig"] = config
            else:
                mapped.update(config)
    if isinstance(params.get("imageConfig"), dict):
        mapped["imageConfig"] = params["imageConfig"]
    if is_gemini_image_model(model):
        if mapped.get("sampleCount", 1) != 1:
            # litellm fans n > 1 out into n requests; literllm sends one request per call.
            raise exceptions.UnsupportedParamsError(
                message=f"literllm sends one request per call; n={mapped['sampleCount']} is not supported for {model}",
                llm_provider=PROVIDER,
                model=model,
            )
        generation_config: dict = {"response_modalities": ["IMAGE", "TEXT"]}
        image_config = dict(mapped.get("imageConfig") or {})
        if not _supports_image_size(model):
            image_config.pop("imageSize", None)
        if image_config:
            generation_config["imageConfig"] = image_config
        body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": generation_config}
        url = _url(api_base, model, "generateContent")
    else:
        body = {"instances": [{"prompt": prompt}], "parameters": mapped}
        url = _url(api_base, model, "predict")
    return Request("POST", url, headers=_headers(api_key, params), json=body)


def _modality_sum(details) -> dict:
    out = {"image_tokens": 0, "text_tokens": 0}
    for d in details:
        if not isinstance(d, dict):
            continue
        mod = str(d.get("modality", "")).upper()
        v = d.get("tokenCount", d.get("token_count", 0))
        v = v if isinstance(v, int) else 0
        if mod == "IMAGE":
            out["image_tokens"] += v
        elif mod == "TEXT":
            out["text_tokens"] += v
    return out


def image_usage(meta: dict) -> dict:
    """``transform_gemini_image_usage``, as the dict litellm's ``ImageUsage.model_dump()`` gives."""
    for key in ("promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount", "totalTokenCount",
                "cachedContentTokenCount", "toolUsePromptTokenCount"):
        value = meta.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            # litellm validates usageMetadata with pydantic, whose ValidationError is a ValueError.
            raise ValueError(f"usageMetadata.{key} must be an integer, got {value!r}")
    prompt = meta.get("promptTokenCount", 0)
    candidates = meta.get("candidatesTokenCount", 0)
    reasoning = meta.get("thoughtsTokenCount", 0)
    total = meta.get("totalTokenCount", 0)
    inclusive = prompt + candidates + meta.get("toolUsePromptTokenCount", 0) == total
    completion = candidates + (0 if inclusive else reasoning)
    input_mod = _modality_sum(meta.get("promptTokensDetails") or meta.get("prompt_tokens_details") or [])
    cache_details = meta.get("cacheTokensDetails") or meta.get("cache_tokens_details") or []
    cached_mod = _modality_sum(cache_details)
    cached_details = (
        {"text_tokens": cached_mod["text_tokens"], "audio_tokens": None, "image_tokens": cached_mod["image_tokens"]}
        if cache_details
        else None
    )
    input_details = {
        "image_tokens": input_mod["image_tokens"],
        "text_tokens": input_mod["text_tokens"],
        "cached_tokens": 0 if meta.get("cachedContentTokenCount") is None else meta["cachedContentTokenCount"],
        "cached_tokens_details": cached_details,
    }
    output_details: dict = {}
    cand_details = meta.get("candidatesTokensDetails") or meta.get("candidates_tokens_details") or []
    if cand_details:
        mod = _modality_sum(cand_details)
        non_reasoning = max(candidates - (reasoning if inclusive else 0), 0)
        known = mod["text_tokens"] + mod["image_tokens"]
        text = (
            max(mod["text_tokens"] - (known - non_reasoning), 0)
            if known > non_reasoning
            else mod["text_tokens"] + non_reasoning - known
        )
        output_details = {"image_tokens": mod["image_tokens"], "text_tokens": text}
    if "thoughtsTokenCount" in meta:
        output_details["reasoning_tokens"] = reasoning
    # ImageUsage also carries the chat-style fields, as its Usage wrappers dump them.
    prompt_details = {
        "audio_tokens": None,
        "cached_tokens": input_details["cached_tokens"],
        "image_tokens": input_details["image_tokens"],
        "text_tokens": input_details["text_tokens"],
        "video_tokens": None,
        "initial_prompt_tokens": None,
    }
    if cached_details is not None:
        prompt_details["cached_tokens_details"] = cached_details
    completion_details = (
        {
            "accepted_prediction_tokens": None,
            "audio_tokens": None,
            "reasoning_tokens": None,
            "rejected_prediction_tokens": None,
            "text_tokens": None,
            "image_tokens": None,
            "video_tokens": None,
            **output_details,
        }
        if output_details
        else None
    )
    return {
        "completion_tokens": completion,
        "prompt_tokens": prompt,
        "total_tokens": total,
        "completion_tokens_details": completion_details,
        "prompt_tokens_details": prompt_details,
        "input_tokens": prompt,
        "input_tokens_details": input_details,
        "output_tokens": completion,
        "output_tokens_details": output_details,
    }


def _empty_image_error(payload: dict, model: str) -> exceptions.APIError:
    feedback = payload.get("promptFeedback") or {}
    if feedback.get("blockReason"):
        return ImageRefusalError(
            message=f"Gemini blocked the image prompt, blockReason={feedback['blockReason']}",
            llm_provider=PROVIDER,
            model=model,
            status_code=400,
            provider_specific_fields={
                "block_reason": feedback["blockReason"],
                "block_reason_message": feedback.get("blockReasonMessage"),
            },
        )
    candidates = [c for c in payload.get("candidates") or [] if isinstance(c, dict)]
    for c in candidates:
        reason = c.get("finishReason")
        if reason and reason not in _REASONS_WITHOUT_A_POLICY_VERDICT and FINISH_REASONS.get(reason) == "content_filter":
            return ImageRefusalError(
                message=f"Gemini refused to return an image, finishReason={reason}",
                llm_provider=PROVIDER,
                model=model,
                status_code=400,
                provider_specific_fields={"finish_reason": reason, "finish_message": c.get("finishMessage")},
            )
    reasons = ",".join(c.get("finishReason") or "none" for c in candidates) or "none"
    return UnservedImageError(
        message=f"Gemini returned no image, finishReason={reasons}", llm_provider=PROVIDER, model=model, status_code=422
    )


def _malformed_image_payload(what: str) -> ValueError:
    # litellm rejects these with a pydantic ValidationError (a ValueError) that never echoes the payload.
    return ValueError(f"Gemini image response is malformed: {what}")


def _mentions(value, word: str) -> bool:
    if isinstance(value, str):
        return word in value
    return isinstance(value, list) and any(isinstance(v, str) and word in v for v in value)


def _check_image_payload(model, payload) -> None:
    """The payload shapes litellm's response models refuse (``ImageResponse`` parsing in
    ``llms/gemini/image_generation/transformation.py``); empty containers pass."""
    if not isinstance(payload, dict):
        raise _malformed_image_payload("the body is not an object")
    if not is_gemini_image_model(model):
        predictions = payload.get("predictions", [])
        if predictions is None or (predictions and not isinstance(predictions, (list, dict))):
            raise _malformed_image_payload("predictions is not a list")
        if isinstance(predictions, list) and any(not isinstance(p, dict) for p in predictions):
            raise _malformed_image_payload("a prediction is not an object")
        return
    if "usageMetadata" in payload and not isinstance(payload["usageMetadata"], dict):
        raise _malformed_image_payload("usageMetadata is not an object")
    candidates = payload.get("candidates", [])
    if candidates is None or isinstance(candidates, (int, float)) or (isinstance(candidates, str) and candidates):
        raise _malformed_image_payload("candidates is not a list")
    for candidate in candidates if isinstance(candidates, list) else []:
        if not isinstance(candidate, dict):
            raise _malformed_image_payload("a candidate is not an object")
        if "content" not in candidate:
            continue
        content = candidate["content"]
        if not isinstance(content, dict):
            raise _malformed_image_payload("a candidate content is not an object")
        if "parts" not in content:
            continue
        parts = content["parts"]
        if parts is None:
            raise _malformed_image_payload("content parts is null")
        if isinstance(parts, dict):
            if "inlineData" in parts:
                raise _malformed_image_payload("content parts is not a list")
            parts = [parts]
        for part in parts if isinstance(parts, list) else []:
            if part is None or isinstance(part, (int, float)) or _mentions(part, "inlineData"):
                raise _malformed_image_payload("a content part is malformed")
            if isinstance(part, dict) and "inlineData" in part:
                inline = part["inlineData"]
                if inline is None or isinstance(inline, (int, float)) or _mentions(inline, "data"):
                    raise _malformed_image_payload("a part's inlineData is malformed")


def image_response(model, payload, *, params=None):
    from ..types import ImageResponse

    _check_image_payload(model, payload)
    data = []
    usage = None
    if is_gemini_image_model(model):
        for candidate in payload.get("candidates") or []:
            for part in (candidate.get("content") or {}).get("parts") or []:
                if isinstance(part, dict) and isinstance(part.get("inlineData"), dict) and "data" in part["inlineData"]:
                    sig = part.get("thoughtSignature")
                    data.append(
                        {
                            "b64_json": part["inlineData"]["data"],
                            "url": None,
                            "provider_specific_fields": {"thought_signature": sig} if sig else None,
                        }
                    )
        if "usageMetadata" in payload:
            usage = image_usage(payload["usageMetadata"])
            # litellm get_gemini_image_web_search_requests: the distinct search queries.
            web_requests = grounding_requests(_grounding_of(payload)[0])[0]
            if web_requests:
                usage["web_search_requests"] = web_requests
        if not data:
            error = _empty_image_error(payload, model)
            refusal = (getattr(error, "provider_specific_fields", None) or {}).get("finish_reason")
            if isinstance(payload.get("usageMetadata"), dict) and refusal not in _REFUSALS_GOOGLE_DOES_NOT_CHARGE:
                # The failure log bills what Google charged for the answer (litellm billed_answer).
                error.response = ModelResponse(model=model, choices=[], usage=_usage_fields(payload))
            raise error
    else:
        for prediction in payload.get("predictions") or []:
            data.append({"b64_json": prediction.get("bytesBase64Encoded"), "url": None})
    return ImageResponse(data=data, usage=usage)
