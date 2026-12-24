"""JSON Schema to Gemini schema, ported from litellm's ``llms/vertex_ai/common_utils.py``
(``build_vertex_schema``, ``build_json_schema``, ``parameters_json_schema_for``) and
``utils.py`` (``remove_additional_properties``, ``remove_strict_from_schema``)."""

from __future__ import annotations

import copy
import re

# The fields of litellm's ``types/llms/vertex_ai.py::Schema``.
SCHEMA_FIELDS = frozenset(
    {
        "type",
        "format",
        "title",
        "description",
        "nullable",
        "default",
        "items",
        "minItems",
        "maxItems",
        "enum",
        "properties",
        "propertyOrdering",
        "required",
        "minProperties",
        "maxProperties",
        "minimum",
        "maximum",
        "minLength",
        "maxLength",
        "pattern",
        "example",
        "anyOf",
    }
)
_EXACT_INT_MAX = 2**53 - 1
_UNION_KEYS = ("anyOf", "oneOf", "allOf")
_GEMINI_2_PLUS = re.compile(r"gemini-(?:[2-9]|[1-9]\d+)(?:\.|\-)")


def supports_response_json_schema(model: str) -> bool:
    return bool(_GEMINI_2_PLUS.search(model.lower()))


def remove_additional_properties(schema):
    if isinstance(schema, dict):
        if schema.get("additionalProperties") is False:
            del schema["additionalProperties"]
        for v in schema.values():
            remove_additional_properties(v)
    elif isinstance(schema, list):
        for v in schema:
            remove_additional_properties(v)
    return schema


def remove_strict(schema):
    if isinstance(schema, dict):
        schema.pop("strict", None)
        for v in schema.values():
            remove_strict(v)
    elif isinstance(schema, list):
        for v in schema:
            remove_strict(v)
    return schema


def has_const(schema) -> bool:
    if isinstance(schema, dict):
        return "const" in schema or any(has_const(v) for v in schema.values())
    if isinstance(schema, list):
        return any(has_const(v) for v in schema)
    return False


def _pinnable_type(value):
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer" if -_EXACT_INT_MAX <= value <= _EXACT_INT_MAX else None
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    return None


def _type_holds(declared, json_type) -> bool:
    if declared is None:
        return True
    types = [declared] if isinstance(declared, str) else declared if isinstance(declared, list) else []
    types = [t.lower() for t in types if isinstance(t, str)]
    return json_type in types or (json_type == "integer" and "number" in types)


def pin_scalar_consts(schema, *, pins_empty_string: bool) -> None:
    """A scalar ``const`` becomes a one-value ``enum``: Gemini ignores ``const``."""
    if isinstance(schema, list):
        for v in schema:
            pin_scalar_consts(v, pins_empty_string=pins_empty_string)
        return
    if not isinstance(schema, dict):
        return
    declared = schema.get("type")
    const = schema.get("const")
    unresolved = any(k in schema for k in ("anyOf", "oneOf")) or "$ref" in schema
    unpinned_empty = const == "" and not pins_empty_string
    if isinstance(const, float) and const.is_integer() and _type_holds(declared, "integer") and declared is not None:
        const = int(const)
        schema["const"] = const
    json_type = None if ("const" not in schema or unresolved or unpinned_empty) else _pinnable_type(const)
    if json_type is not None and _type_holds(declared, json_type):
        del schema["const"]
        schema["enum"] = [const]
        schema["type"] = declared if isinstance(declared, str) else json_type
    if unpinned_empty and declared is None and not unresolved:
        schema["type"] = "string"
    for v in list(schema.values()):
        if isinstance(v, (dict, list)):
            pin_scalar_consts(v, pins_empty_string=pins_empty_string)


def _unpack_defs(node, defs, chain=()):
    if isinstance(node, list):
        for i, v in enumerate(node):
            node[i] = _unpack_defs(v, defs, chain)
        return node
    if not isinstance(node, dict):
        return node
    local = {**defs, **(node.pop("$defs", None) or {}), **(node.pop("definitions", None) or {})}
    ref = node.get("$ref")
    if isinstance(ref, str):
        name = ref.rsplit("/", 1)[-1]
        if name in local and name not in chain and ref.startswith(("#/$defs/", "#/definitions/")):
            target = copy.deepcopy(local[name])
            siblings = {k: v for k, v in node.items() if k != "$ref"}
            target = _unpack_defs(target, local, chain + (name,))
            if isinstance(target, dict):
                return {**target, **siblings}
            return target
        return node
    for k, v in list(node.items()):
        node[k] = _unpack_defs(v, local, chain)
    return node


def _convert_schema_types(schema):
    if not isinstance(schema, dict):
        return
    t = schema.get("type")
    if isinstance(t, list) and len(t) > 1:
        specific = ("properties", "required", "additionalProperties", "items", "minItems", "maxItems",
                    "minProperties", "maxProperties")
        any_of = []
        for x in t:
            if not isinstance(x, str):
                continue
            if x == "null":
                any_of.append({"type": "null"})
            elif x in ("object", "array"):
                item = {"type": x}
                for f in specific:
                    if f in schema:
                        item[f] = copy.deepcopy(schema[f])
                any_of.append(item)
            elif x == "integer" and isinstance(schema.get("enum"), list):
                any_of.append({"type": x, "enum": [v for v in schema["enum"] if v is not None]})
            else:
                any_of.append({"type": x})
        if any(x in ("object", "array") for x in t if isinstance(x, str)):
            for f in specific:
                schema.pop(f, None)
        schema["anyOf"] = any_of
        schema.pop("type")
    elif isinstance(t, list) and len(t) == 1:
        schema["type"] = t[0]
    props = schema.get("properties")
    if isinstance(props, dict):
        for v in props.values():
            _convert_schema_types(v)
    if "items" in schema:
        _convert_schema_types(schema["items"])
    if isinstance(schema.get("anyOf"), list):
        for v in schema["anyOf"]:
            _convert_schema_types(v)


def _anyof_null_to_nullable(schema):
    if not isinstance(schema, dict):
        return
    anyof = schema.get("anyOf")
    if isinstance(anyof, list):
        non_null = [a for a in anyof if not (isinstance(a, dict) and a.get("type") == "null")]
        has_null = len(non_null) < len(anyof)
        anyof[:] = non_null or anyof[:1]
        for a in anyof:
            if not isinstance(a, dict):
                continue
            if not a:
                a["type"] = "object"
            if has_null:
                a["nullable"] = True
            _anyof_null_to_nullable(a)
    props = schema.get("properties")
    if props is not None:
        for v in props.values():
            _anyof_null_to_nullable(v)
    if schema.get("items") is not None:
        _anyof_null_to_nullable(schema["items"])


def _fix_enum_empty_strings(schema):
    if not isinstance(schema, dict):
        return
    if isinstance(schema.get("enum"), list):
        schema["enum"] = [None if v == "" else v for v in schema["enum"]]
    props = schema.get("properties")
    if props is not None:
        for v in props.values():
            _fix_enum_empty_strings(v)
    if schema.get("items") is not None:
        _fix_enum_empty_strings(schema["items"])


def _integer_enum(values):
    out = []
    for v in values:
        if isinstance(v, bool):
            return None
        if isinstance(v, int) and -_EXACT_INT_MAX <= v <= _EXACT_INT_MAX:
            out.append(str(v))
        elif isinstance(v, str) and re.fullmatch(r"-?[0-9]{1,16}", v) and -_EXACT_INT_MAX <= int(v) <= _EXACT_INT_MAX:
            out.append(str(int(v)))
        else:
            return None
    return out or None


def _fix_enum_types(schema, send_integer_enums):
    if not isinstance(schema, dict):
        return
    if isinstance(schema.get("enum"), list):
        t = schema.get("type")
        keep = isinstance(t, str) and t.lower() == "string"
        if not keep and isinstance(schema.get("anyOf"), list):
            keep = any(
                isinstance(a, dict) and isinstance(a.get("type"), str) and a["type"].lower() == "string"
                for a in schema["anyOf"]
            )
        if not keep:
            ints = (
                _integer_enum(schema["enum"])
                if send_integer_enums and isinstance(t, str) and t.lower() == "integer"
                else None
            )
            if ints is not None:
                schema["enum"] = ints
            else:
                schema.pop("enum", None)
    props = schema.get("properties")
    if props is not None:
        for v in props.values():
            _fix_enum_types(v, send_integer_enums)
    if schema.get("items") is not None:
        _fix_enum_types(schema["items"], send_integer_enums)
    if isinstance(schema.get("anyOf"), list):
        for a in schema["anyOf"]:
            _fix_enum_types(a, send_integer_enums)


def _process_items(schema):
    if not isinstance(schema, dict):
        return
    t = schema.get("type")
    if isinstance(t, str) and t.lower() == "array" and ("items" not in schema or schema.get("items") == {}):
        schema["items"] = {"type": "object"}
    for v in schema.values():
        if isinstance(v, dict):
            _process_items(v)
        elif isinstance(v, list):
            for x in v:
                _process_items(x)


def _add_object_type(schema):
    if not isinstance(schema, dict):
        return
    if not any(k in schema for k in ("type", "anyOf", "oneOf", "allOf")):
        schema["type"] = "object"
    props = schema.get("properties")
    if props is not None:
        if "required" in schema and schema["required"] is None:
            schema.pop("required")
        if not props:
            schema.pop("properties", None)
            schema.pop("required", None)
            schema["type"] = "object"
        else:
            schema["type"] = "object"
            for v in props.values():
                _add_object_type(v)
    if schema.get("items") is not None:
        _add_object_type(schema["items"])
    for k in _UNION_KEYS:
        if isinstance(schema.get(k), list):
            for v in schema[k]:
                _add_object_type(v)


def _filter_fields(schema):
    if not isinstance(schema, dict):
        return schema
    if schema.get("anyOf"):
        title, desc = schema.get("title"), schema.get("description")
        any_of = schema["anyOf"]
        if (title or desc) and isinstance(any_of, list) and all(isinstance(i, dict) for i in any_of):
            for i in any_of:
                if title:
                    i["title"] = title
                if desc:
                    i["description"] = desc
        schema = {"anyOf": any_of}
    out = {}
    for k, v in schema.items():
        if k not in SCHEMA_FIELDS:
            continue
        if k == "properties" and isinstance(v, dict):
            out[k] = {name: _filter_fields(s) for name, s in v.items()}
        elif k == "format":
            if v in ("enum", "date-time"):
                out[k] = v
        elif k == "items" and isinstance(v, dict):
            out[k] = _filter_fields(v)
        elif k == "anyOf" and isinstance(v, list):
            out[k] = [_filter_fields(i) for i in v]
        else:
            out[k] = v
    return out


def _property_ordering(schema):
    if isinstance(schema.get("properties"), dict):
        schema.setdefault("propertyOrdering", list(schema["properties"]))
        for v in schema["properties"].values():
            if isinstance(v, dict):
                _property_ordering(v)
    if isinstance(schema.get("items"), dict):
        _property_ordering(schema["items"])
    return schema


def build_vertex_schema(parameters: dict, *, add_property_ordering=False, send_integer_enums=False, pin_consts=True):
    """OpenAPI-style schema Gemini takes as ``parameters`` / ``responseSchema``.
    Edits ``parameters`` in place and returns the filtered result."""
    defs = parameters.pop("$defs", {})
    parameters = _unpack_defs(parameters, defs)
    if pin_consts:
        pin_scalar_consts(parameters, pins_empty_string=False)
    _convert_schema_types(parameters)
    _anyof_null_to_nullable(parameters)
    _fix_enum_empty_strings(parameters)
    _fix_enum_types(parameters, send_integer_enums)
    _process_items(parameters)
    _add_object_type(parameters)
    parameters = _filter_fields(parameters)
    if add_property_ordering:
        _property_ordering(parameters)
    return parameters


def build_json_schema(parameters: dict, pin_consts=True) -> dict:
    """Standard JSON Schema for ``responseJsonSchema`` (Gemini 2.0+), left as is apart from const pins."""
    schema = copy.deepcopy(parameters)
    if pin_consts:
        pin_scalar_consts(schema, pins_empty_string=True)
    return schema


def _root_cannot_be_parameters(root: dict) -> bool:
    t = root.get("type")
    object_type = (
        t is None
        or (isinstance(t, str) and t.lower() == "object")
        or (isinstance(t, list) and len(t) == 1 and isinstance(t[0], str) and t[0].lower() == "object")
    )
    return any(k in root for k in _UNION_KEYS) or not object_type


def parameters_json_schema_for(parameters: dict, pin_consts=True):
    """The tool's schema as ``parametersJsonSchema`` when its root cannot be Gemini ``parameters``."""
    root = parameters
    defs = parameters.get("$defs") if isinstance(parameters.get("$defs"), dict) else {}
    seen = set()
    chain = [root]
    while isinstance(root.get("$ref"), str) and root["$ref"].startswith("#/$defs/"):
        name = root["$ref"][len("#/$defs/"):]
        if name in seen or not isinstance(defs.get(name), dict):
            break
        seen.add(name)
        root = defs[name]
        chain.append(root)
    if not any(_root_cannot_be_parameters(s) for s in chain):
        return None
    schema = copy.deepcopy(parameters)
    if pin_consts:
        pin_scalar_consts(schema, pins_empty_string=True)
    return schema
