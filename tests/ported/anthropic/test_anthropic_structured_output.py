"""Ported from litellm tests/unit/llms/anthropic/test_anthropic_structured_output.py.

literllm takes no pydantic classes; each schema below is the json_schema litellm's
``get_json_schema_from_pydantic_object`` produced for the upstream model at the pin.
"""

import pytest

from literllm.providers.anthropic import _output_format


def _rf(json_schema):
    return {"type": "json_schema", "json_schema": json_schema}


class TestAnthropicStructuredOutput:
    def test_max_length_on_list_field_filtered(self):
        json_schema = {
            "schema": {
                "properties": {
                    "items": {"description": "List of items", "items": {"type": "string"}, "maxItems": 5, "title": "Items", "type": "array"},
                    "name": {"description": "Name field", "title": "Name", "type": "string"},
                },
                "required": ["items", "name"],
                "title": "ResponseModel",
                "type": "object",
            },
            "name": "ResponseModel",
            "strict": True,
        }
        output_format = _output_format(_rf(json_schema))
        assert output_format is not None
        assert "schema" in output_format
        transformed = output_format["schema"]
        assert "maxItems" not in transformed["properties"]["items"]
        assert transformed["properties"]["items"]["type"] == "array"
        assert "description" in transformed["properties"]["items"]

    def test_min_length_on_list_field_filtered(self):
        json_schema = {
            "schema": {
                "properties": {
                    "items": {"description": "List of items", "items": {"type": "string"}, "minItems": 2, "title": "Items", "type": "array"}
                },
                "required": ["items"],
                "title": "ResponseModel",
                "type": "object",
            },
            "name": "ResponseModel",
            "strict": True,
        }
        output_format = _output_format(_rf(json_schema))
        assert output_format is not None
        assert "minItems" not in output_format["schema"]["properties"]["items"]

    def test_nested_array_constraints_filtered(self):
        json_schema = {
            "schema": {
                "$defs": {
                    "NestedItem": {
                        "properties": {"tags": {"items": {"type": "string"}, "maxItems": 3, "title": "Tags", "type": "array"}},
                        "required": ["tags"],
                        "title": "NestedItem",
                        "type": "object",
                    }
                },
                "properties": {"items": {"items": {"$ref": "/$defs/NestedItem"}, "maxItems": 5, "title": "Items", "type": "array"}},
                "required": ["items"],
                "title": "ResponseModel",
                "type": "object",
            },
            "name": "ResponseModel",
            "strict": True,
        }
        output_format = _output_format(_rf(json_schema))
        assert output_format is not None
        transformed = output_format["schema"]
        assert "maxItems" not in transformed["properties"]["items"]
        if "$defs" in transformed:
            nested = transformed["$defs"].get("NestedItem", {})
            if "properties" in nested and "tags" in nested["properties"]:
                assert "maxItems" not in nested["properties"]["tags"]

    def test_other_constraints_preserved(self):
        json_schema = {
            "schema": {
                "properties": {
                    "name": {"description": "Name", "maxLength": 100, "minLength": 1, "title": "Name", "type": "string"},
                    "age": {"description": "Age", "maximum": 150, "minimum": 0, "title": "Age", "type": "integer"},
                    "items": {"description": "Items list", "items": {"type": "string"}, "title": "Items", "type": "array"},
                },
                "required": ["name", "age", "items"],
                "title": "ResponseModel",
                "type": "object",
            },
            "name": "ResponseModel",
            "strict": True,
        }
        output_format = _output_format(_rf(json_schema))
        assert output_format is not None
        transformed = output_format["schema"]
        name_schema = transformed["properties"]["name"]
        assert "maxLength" not in name_schema
        assert "minLength" not in name_schema
        assert "minimum length: 1" in name_schema["description"]
        assert "maximum length: 100" in name_schema["description"]
        age_schema = transformed["properties"]["age"]
        assert "minimum" not in age_schema
        assert "maximum" not in age_schema
        assert "minimum value: 0" in age_schema["description"]
        assert "maximum value: 150" in age_schema["description"]


class TestAnthropicOutputFormatSchemaBudget:
    @staticmethod
    def _response_format(schema: dict) -> dict:
        return {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}

    def test_schema_bomb_rejected(self):
        big = {"type": "string", "description": "x" * 200_000}
        schema = {
            "type": "object",
            "$defs": {"Big": big},
            "properties": {f"p{i}": {"$ref": "#/$defs/Big"} for i in range(60)},
        }
        with pytest.raises(ValueError, match="budget"):
            _output_format(self._response_format(schema))

    def test_normal_defs_still_resolve(self):
        schema = {
            "type": "object",
            "$defs": {"Item": {"type": "string", "description": "an item"}},
            "properties": {"a": {"$ref": "#/$defs/Item"}, "b": {"$ref": "#/$defs/Item"}},
        }
        output_format = _output_format(self._response_format(schema))
        assert output_format is not None
        resolved = output_format["schema"]["properties"]
        assert resolved["a"]["type"] == "string"
        assert resolved["b"]["type"] == "string"
        assert "$ref" not in str(resolved)
