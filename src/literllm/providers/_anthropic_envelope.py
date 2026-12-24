"""The JSON-mode answer envelope: when Claude answers ``response_format`` through
the ``json_tool_call`` tool it sometimes wraps the schema object (``{"values": ...}``,
``{"name": "json_tool_call", "parameters": {...}}``, a label key, one block per
field). These helpers find the answer inside, for whole replies and for streams.

Ported from litellm 1.113.3 ``llms/base_llm/base_utils.py`` (``ResponseFormatSchema``
through ``names_a_response_format_property``) and the verdict helpers of
``llms/anthropic/chat/handler.py``.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import secrets
from dataclasses import dataclass

ENVELOPE_NAME_KEYS = frozenset({"name", "tool_name"})


@dataclass(frozen=True, slots=True)
class Schema:
    declared_names: frozenset
    required_names: frozenset = frozenset()
    allows_undeclared_keys: bool = False

    @property
    def accepts_a_lone_undeclared_key(self) -> bool:
        return self.allows_undeclared_keys and not self.required_names


@dataclass(frozen=True, slots=True)
class SourceNumber:
    """A number kept as the model wrote it (out of float range, or past the int digit limit)."""

    text: str


def _is_json_object(value) -> bool:
    return isinstance(value, dict) and all(isinstance(k, str) for k in value)


def _names(value) -> frozenset:
    if isinstance(value, (list, tuple, set, frozenset)) and all(isinstance(v, str) for v in value):
        return frozenset(value)
    return frozenset()


def schema_of(value) -> Schema | None:
    """``response_format_schema``."""
    if not _is_json_object(value):
        return None
    properties = value.get("properties", {})
    if not _is_json_object(properties):
        return None
    required = _names(value.get("required", ()))
    ap = value.get("additionalProperties")
    allows = ap is True or _is_json_object(ap) or bool(_is_json_object(value.get("patternProperties")) and value.get("patternProperties"))
    return Schema(declared_names=frozenset(properties) | required, required_names=required, allows_undeclared_keys=allows)


def _source_float(text: str):
    value = float(text)
    written_as_zero = not any(d in "123456789" for d in text.lower().partition("e")[0])
    return value if math.isfinite(value) and (value != 0 or written_as_zero) else SourceNumber(text)


def _source_int(text: str):
    try:
        return int(text)
    except ValueError:
        return SourceNumber(text)


def decoded_object(text: str):
    """``decoded_answer_object``: the JSON object in ``text``, numbers kept as written."""
    try:
        decoded = json.loads(text, parse_float=_source_float, parse_int=_source_int)
    except (ValueError, RecursionError):
        return None
    return decoded if isinstance(decoded, dict) else None


def answer_json_text(value, *, ensure_ascii: bool) -> str:
    marker = secrets.token_hex(16)
    encoded = json.dumps(value, ensure_ascii=ensure_ascii, default=lambda n: marker + n.text)
    return re.sub(f'"{marker}([^"]*)"', r"\1", encoded)


_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def answer_json(value) -> str:
    """``response_format_answer_json``."""
    text = answer_json_text(value, ensure_ascii=False)
    return answer_json_text(value, ensure_ascii=True) if _LONE_SURROGATE.search(text) else text


def _object_or_encoded_object(value):
    return decoded_object(value) if isinstance(value, str) else (value if isinstance(value, dict) else None)


def _label_keys(obj: dict, schema: Schema) -> frozenset:
    if not schema.required_names:
        return frozenset()
    return frozenset(k for k, v in obj.items() if isinstance(v, str) and k not in schema.declared_names)


def _layer(obj: dict, schema: Schema, tool_name: str):
    name_keys = frozenset(k for k in ENVELOPE_NAME_KEYS if obj.get(k) == tool_name)
    label_keys = name_keys or _label_keys(obj, schema)
    wrapper_keys = tuple(k for k in obj if k not in label_keys)
    if len(wrapper_keys) != 1 or wrapper_keys[0] in schema.declared_names:
        return None
    wrapped = obj[wrapper_keys[0]]
    inner = _object_or_encoded_object(wrapped) if name_keys else (wrapped if isinstance(wrapped, dict) else None)
    return None if inner is None else (inner, bool(name_keys))


def _layers(obj: dict, schema: Schema, tool_name: str):
    layer = _layer(obj, schema, tool_name)
    while layer is not None:
        yield layer
        layer = _layer(layer[0], schema, tool_name)


def _shares_a_schema_key(candidate: dict, schema: Schema) -> bool:
    return not schema.accepts_a_lone_undeclared_key and not schema.declared_names.isdisjoint(candidate)


def envelope_contents(obj: dict, schema: Schema, tool_name: str):
    """``response_format_envelope_contents``: the answer inside, or ``None``."""
    walk = _layers(obj, schema, tool_name)
    layers = tuple(walk if schema.declared_names else itertools.islice(walk, 1))
    found = next((inner for inner, _ in layers if _shares_a_schema_key(inner, schema)), None)
    if found is not None:
        return found
    found = next((inner for inner, names_tool in layers if names_tool), None)
    if found is not None:
        return found
    return None if "values" in schema.declared_names else obj.get("values")


def unwrap_envelope(obj: dict, schema: Schema, tool_name: str):
    """``unwrap_response_format_envelope``."""
    contents = envelope_contents(obj, schema, tool_name)
    return obj if contents is None else contents


def _field_names(blocks, key, schema):
    names = tuple(v for v in (b[key] for b in blocks) if isinstance(v, str) and v in schema.declared_names)
    return names if len(frozenset(names)) == len(blocks) else None


def _repeated_label(blocks, key) -> bool:
    return isinstance(blocks[0][key], str) and all(b[key] == blocks[0][key] for b in blocks)


def _value_key(blocks, keys):
    if len(keys) == 1:
        return next(iter(keys))
    varying = tuple(k for k in keys if not _repeated_label(blocks, k))
    return varying[0] if len(varying) == 1 else None


def _split_answer_fields(blocks, schema):
    keys = frozenset(blocks[0])
    if not keys.isdisjoint(schema.declared_names) or any(frozenset(b) != keys for b in blocks):
        return None
    named = tuple((k, n) for k in keys if (n := _field_names(blocks, k, schema)) is not None)
    if len(named) != 1:
        return None
    ((name_key, field_names),) = named
    value_key = _value_key(blocks, keys - {name_key})
    if value_key is None:
        return None
    return dict(zip(field_names, (b[value_key] for b in blocks), strict=True))


def _merged_partial_answers(blocks, schema):
    keys = frozenset(itertools.chain.from_iterable(blocks))
    if not keys <= schema.declared_names or len(keys) != sum(len(b) for b in blocks):
        return None
    return dict(itertools.chain.from_iterable(b.items() for b in blocks))


def split_answer(encoded_blocks, schema: Schema):
    """``split_response_format_answer``."""
    decoded = tuple(decoded_object(e) for e in encoded_blocks)
    blocks = tuple(b for b in decoded if b is not None)
    if len(blocks) < 2 or len(blocks) != len(decoded):
        return None
    named = _split_answer_fields(blocks, schema)
    return named if named is not None else _merged_partial_answers(blocks, schema)


def partial_answer(encoded_block: str, schema: Schema):
    block = decoded_object(encoded_block)
    return block if block is not None and frozenset(block) <= schema.declared_names else None


def names_a_property(encoded_block: str, schema: Schema) -> bool:
    block = decoded_object(encoded_block)
    if block is None:
        return False
    return any(isinstance(v, str) and v in schema.declared_names for v in block.values())


# --- streaming verdicts (handler.py) ---

_FIRST_OBJECT_KEY = re.compile(r'^\s*\{\s*"((?:[^"\\]|\\.)*)"\s*:')
_OBJECT_KEY_PREFIX = re.compile(r'^\s*(?:\{\s*(?:"(?:[^"\\]|\\.)*\\?(?:"\s*)?)?)?$')
_NAME_KEY_PATTERN = "|".join(sorted(ENVELOPE_NAME_KEYS))
_FIRST_NAME_VALUE = re.compile(r'^\s*\{\s*"(?:' + _NAME_KEY_PATTERN + r')"\s*:\s*"((?:[^"\\]|\\.)*)"')
_NAME_VALUE_PREFIX = re.compile(r'^\s*\{\s*"(?:' + _NAME_KEY_PATTERN + r')"\s*:\s*(?:"(?:[^"\\]|\\.)*\\?)?$')
_STRING_VALUE_THEN_KEY = re.compile(r'^"(?:[^"\\]|\\.)*"\s*,\s*"((?:[^"\\]|\\.)*)"\s*:')
_LABEL_THEN_KEY = re.compile(r'"((?:[^"\\]|\\.)*)"\s*,\s*"((?:[^"\\]|\\.)*)"\s*:\s*')
_LEADING_LABELS = re.compile(r'(?:"(?:[^"\\]|\\.)*"\s*,\s*"(?:[^"\\]|\\.)*"\s*:\s*)*')
_CLOSED_STRING = re.compile(r'"((?:[^"\\]|\\.)*)"')
UNDECIDED_PREFIX_LIMIT = 4096


def _key_after_a_string_verdict(start: str, schema: Schema) -> str:
    m = _STRING_VALUE_THEN_KEY.match(start)
    if m is None:
        return "undecided"
    return "pass_through" if m.group(1) in schema.declared_names else "hold"


def _is_a_label(text: str, schema: Schema, tool_name: str) -> bool:
    return text in schema.declared_names or text == tool_name


def _label_verdict(label, next_key, schema, tool_name) -> str:
    if _is_a_label(label, schema, tool_name):
        return "hold"
    return "pass_through" if next_key in schema.declared_names else "undecided"


def _leading_labels_verdict(start: str, schema: Schema, tool_name: str) -> str:
    last = _LEADING_LABELS.sub("", start, count=1)
    labelled = start[: len(start) - len(last)]
    for pair in _LABEL_THEN_KEY.finditer(labelled):
        verdict = _label_verdict(pair.group(1), pair.group(2), schema, tool_name)
        if verdict != "undecided":
            return verdict
    label = _CLOSED_STRING.match(last)
    if label is not None and _is_a_label(label.group(1), schema, tool_name):
        return "hold"
    return "undecided" if not last or last.startswith('"') else "pass_through"


def _string_value_verdict(start: str, schema: Schema, tool_name: str) -> str:
    if schema.required_names:
        return _key_after_a_string_verdict(start, schema)
    return _leading_labels_verdict(start, schema, tool_name)


def _first_value_verdict(after: str, schema: Schema, tool_name: str) -> str:
    start = after.lstrip()
    if not start:
        return "undecided"
    if start.startswith('"'):
        return _string_value_verdict(start, schema, tool_name)
    if start.startswith("{") and not schema.accepts_a_lone_undeclared_key:
        return "hold"
    return "pass_through"


def _prefix_verdict(buffered: str, schema: Schema, tool_name: str) -> str:
    first_key = _FIRST_OBJECT_KEY.match(buffered)
    if first_key is None:
        return "undecided" if _OBJECT_KEY_PREFIX.match(buffered) else "pass_through"
    key = first_key.group(1)
    if key in ENVELOPE_NAME_KEYS:
        first_value = _FIRST_NAME_VALUE.match(buffered)
        if first_value is not None and first_value.group(1) == tool_name:
            return "hold"
        if first_value is None and _NAME_VALUE_PREFIX.match(buffered):
            return "undecided"
    if key == "values" and "values" not in schema.declared_names:
        return "hold"
    if key in schema.declared_names or not schema.declared_names:
        return "pass_through"
    return _first_value_verdict(buffered[first_key.end():], schema, tool_name)


def envelope_verdict(buffered: str, schema: Schema, tool_name: str) -> str:
    """``_envelope_verdict``: ``"undecided"``, ``"pass_through"`` or ``"hold"``."""
    verdict = _prefix_verdict(buffered, schema, tool_name)
    if verdict == "undecided" and len(buffered) > UNDECIDED_PREFIX_LIMIT:
        return "hold"
    return verdict


def unwrapped_values_answer(arguments: str) -> str:
    obj = decoded_object(arguments)
    values = None if obj is None else obj.get("values")
    return arguments if values is None else answer_json_text(values, ensure_ascii=True)


def held_answer(held: str, schema: Schema, tool_name: str) -> str:
    obj = decoded_object(held)
    contents = None if obj is None else envelope_contents(obj, schema, tool_name)
    return held if contents is None else answer_json(contents)


def split_answer_text(blocks, schema: Schema, tool_name: str) -> str:
    answer = split_answer(blocks, schema)
    if answer is not None:
        return answer_json(answer)
    return "".join(held_answer(b, schema, tool_name) for b in blocks)
