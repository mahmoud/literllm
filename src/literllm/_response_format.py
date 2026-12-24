"""``response_format`` given as a pydantic model class, turned into the
``json_schema`` dict the providers read.

litellm converts the class in ``get_optional_params`` through the provider's
``get_json_schema_from_pydantic_object``: OpenAI's strict schema by default
(``llms/base_llm/base_utils.py`` ``type_to_response_format_param``, which
calls the openai SDK's ``lib/_pydantic.py`` ``to_strict_json_schema``),
Anthropic's ``model_json_schema(ref_template="/$defs/{model}")`` and Gemini's
plain ``model_json_schema()``. Ported here without importing pydantic or the
openai SDK: the class itself supplies ``model_json_schema``.
"""

from __future__ import annotations

import inspect


def is_basemodel_type(value) -> bool:
    """A pydantic ``BaseModel`` subclass, recognized without importing pydantic."""
    return inspect.isclass(value) and any(
        c.__name__ == "BaseModel" and c.__module__.split(".")[0] == "pydantic" for c in value.__mro__
    )


def _wrap(schema: dict, model_class) -> dict:
    return {"type": "json_schema", "json_schema": {"schema": schema, "name": model_class.__name__, "strict": True}}


def type_to_response_format_param(response_format, ref_template: str | None = None) -> dict:
    """litellm's ``type_to_response_format_param`` for a model class: the strict
    schema, or with ``ref_template`` the class's own schema with its refs rewritten."""
    if not is_basemodel_type(response_format):
        raise TypeError(f"Unsupported response_format type - {response_format}")
    if ref_template is not None:
        schema = response_format.model_json_schema(ref_template=ref_template)
    else:
        schema = to_strict_json_schema(response_format)
    return _wrap(schema, response_format)


def plain_response_format_param(response_format) -> dict:
    """Gemini's ``get_json_schema_from_pydantic_object``: ``model_json_schema()``
    as it is, ``$ref`` and ``$defs`` kept."""
    if not is_basemodel_type(response_format):
        return type_to_response_format_param(response_format)
    return _wrap(response_format.model_json_schema(), response_format)


def to_strict_json_schema(model_class) -> dict:
    """The openai SDK's ``to_strict_json_schema`` for a pydantic v2 model class."""
    schema = model_class.model_json_schema()
    return _ensure_strict_json_schema(schema, path=(), root=schema)


def _ensure_strict_json_schema(json_schema, *, path: tuple, root: dict) -> dict:
    """Mutates ``json_schema`` to the ``strict`` form the OpenAI API expects
    (openai ``lib/_pydantic.py``, same name)."""
    if not isinstance(json_schema, dict):
        raise TypeError(f"Expected {json_schema} to be a dictionary; path={path}")

    for key in ("$defs", "definitions"):
        defs = json_schema.get(key)
        if isinstance(defs, dict):
            for name, def_schema in defs.items():
                _ensure_strict_json_schema(def_schema, path=(*path, key, name), root=root)

    if json_schema.get("type") == "object" and "additionalProperties" not in json_schema:
        json_schema["additionalProperties"] = False

    properties = json_schema.get("properties")
    if isinstance(properties, dict):
        json_schema["required"] = list(properties)
        json_schema["properties"] = {
            key: _ensure_strict_json_schema(prop, path=(*path, "properties", key), root=root)
            for key, prop in properties.items()
        }

    items = json_schema.get("items")
    if isinstance(items, dict):
        json_schema["items"] = _ensure_strict_json_schema(items, path=(*path, "items"), root=root)

    any_of = json_schema.get("anyOf")
    if isinstance(any_of, list):
        json_schema["anyOf"] = [
            _ensure_strict_json_schema(v, path=(*path, "anyOf", str(i)), root=root) for i, v in enumerate(any_of)
        ]

    all_of = json_schema.get("allOf")
    if isinstance(all_of, list):
        if len(all_of) == 1:
            json_schema.update(_ensure_strict_json_schema(all_of[0], path=(*path, "allOf", "0"), root=root))
            json_schema.pop("allOf")
        else:
            json_schema["allOf"] = [
                _ensure_strict_json_schema(e, path=(*path, "allOf", str(i)), root=root) for i, e in enumerate(all_of)
            ]

    # A None default carries nothing: the schema stays nullable.
    if "default" in json_schema and json_schema["default"] is None:
        json_schema.pop("default")

    # A $ref beside other keys cannot stand: inline what it points at.
    ref = json_schema.get("$ref")
    if ref and len(json_schema) > 1:
        assert isinstance(ref, str), f"Received non-string $ref - {ref}"
        resolved = _resolve_ref(root=root, ref=ref)
        if not isinstance(resolved, dict):
            raise ValueError(f"Expected `$ref: {ref}` to resolved to a dictionary but got {resolved}")
        json_schema.update({**resolved, **json_schema})
        json_schema.pop("$ref")
        return _ensure_strict_json_schema(json_schema, path=path, root=root)

    return json_schema


def _resolve_ref(*, root: dict, ref: str):
    if not ref.startswith("#/"):
        raise ValueError(f"Unexpected $ref format {ref!r}; Does not start with #/")
    resolved = root
    for key in ref[2:].split("/"):
        value = resolved[key]
        assert isinstance(value, dict), f"encountered non-dictionary entry while resolving {ref} - {resolved}"
        resolved = value
    return resolved
