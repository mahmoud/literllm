"""
Tests for Gemini context circulation (server-side tool invocations).

When includeServerSideToolInvocations=true is set, Gemini returns toolCall/toolResponse
parts for server-side tools (e.g. Google Search). These must be:
1. Extracted from the response into provider_specific_fields["server_side_tool_invocations"]
2. Re-injected as raw toolCall/toolResponse parts when converting messages back to Gemini format
3. The includeServerSideToolInvocations flag must be passed through to toolConfig
"""

from typing import List

from literllm.providers.gemini import convert_messages, server_side_tool_invocations

HttpxPartType = dict


def gemini_convert_messages_with_history(messages):
    return convert_messages(messages, "gemini-2.5-flash")


class VertexGeminiConfig:
    _extract_server_side_tool_invocations = staticmethod(server_side_tool_invocations)

# --- Response extraction tests ---


class TestExtractServerSideToolInvocations:
    """Test _extract_server_side_tool_invocations from response parts."""

    def test_extracts_tool_call_and_response(self):
        """Basic case: one toolCall + one toolResponse with same id."""
        parts: List[HttpxPartType] = [
            {
                "thoughtSignature": "sig_call_1",
                "toolCall": {
                    "toolType": "GOOGLE_SEARCH_WEB",
                    "id": "abc123",
                    "args": {"queries": ["weather Buenos Aires"]},
                },
            },
            {
                "thoughtSignature": "sig_resp_1",
                "toolResponse": {
                    "toolType": "GOOGLE_SEARCH_WEB",
                    "id": "abc123",
                    "response": {"weather": "Sunny, 20°C"},
                },
            },
            {
                "text": "The weather in Buenos Aires is sunny.",
                "thoughtSignature": "sig_text",
            },
        ]

        result = VertexGeminiConfig._extract_server_side_tool_invocations(parts)

        assert result is not None
        assert len(result) == 1
        assert result[0]["tool_type"] == "GOOGLE_SEARCH_WEB"
        assert result[0]["id"] == "abc123"
        assert result[0]["args"] == {"queries": ["weather Buenos Aires"]}
        assert result[0]["response"] == {"weather": "Sunny, 20°C"}
        assert result[0]["thought_signature"] == "sig_call_1"
        assert result[0]["response_thought_signature"] == "sig_resp_1"

    def test_returns_none_when_no_server_side_tools(self):
        """No toolCall/toolResponse parts → returns None."""
        parts: List[HttpxPartType] = [
            {"text": "Hello world", "thoughtSignature": "sig1"},
            {
                "functionCall": {
                    "name": "get_weather",
                    "args": {"location": "Paris"},
                },
                "thoughtSignature": "sig2",
            },
        ]

        result = VertexGeminiConfig._extract_server_side_tool_invocations(parts)
        assert result is None

    def test_multiple_server_side_invocations(self):
        """Multiple toolCall/toolResponse pairs."""
        parts: List[HttpxPartType] = [
            {
                "toolCall": {
                    "toolType": "GOOGLE_SEARCH_WEB",
                    "id": "search1",
                    "args": {"queries": ["query1"]},
                },
                "thoughtSignature": "sig1",
            },
            {
                "toolResponse": {
                    "toolType": "GOOGLE_SEARCH_WEB",
                    "id": "search1",
                    "response": "result1",
                },
                "thoughtSignature": "sig2",
            },
            {
                "toolCall": {
                    "toolType": "GOOGLE_SEARCH_WEB",
                    "id": "search2",
                    "args": {"queries": ["query2"]},
                },
                "thoughtSignature": "sig3",
            },
            {
                "toolResponse": {
                    "toolType": "GOOGLE_SEARCH_WEB",
                    "id": "search2",
                    "response": "result2",
                },
                "thoughtSignature": "sig4",
            },
        ]

        result = VertexGeminiConfig._extract_server_side_tool_invocations(parts)

        assert result is not None
        assert len(result) == 2
        assert result[0]["id"] == "search1"
        assert result[0]["response"] == "result1"
        assert result[1]["id"] == "search2"
        assert result[1]["response"] == "result2"

    def test_tool_call_without_response(self):
        """toolCall without matching toolResponse is still captured."""
        parts: List[HttpxPartType] = [
            {
                "toolCall": {
                    "toolType": "CODE_EXECUTION",
                    "id": "exec1",
                    "args": {"code": "print('hello')"},
                },
            },
        ]

        result = VertexGeminiConfig._extract_server_side_tool_invocations(parts)

        assert result is not None
        assert len(result) == 1
        assert result[0]["id"] == "exec1"
        assert "response" not in result[0]

    def test_extracts_tool_call_and_response_with_different_signatures(self):
        """Case where toolCall and toolResponse have different signatures."""
        parts: List[HttpxPartType] = [
            {
                "thoughtSignature": "sig_call_1",
                "toolCall": {
                    "toolType": "GOOGLE_SEARCH_WEB",
                    "id": "abc123",
                    "args": {"queries": ["weather Buenos Aires"]},
                },
            },
            {
                "thoughtSignature": "sig_resp_1",
                "toolResponse": {
                    "toolType": "GOOGLE_SEARCH_WEB",
                    "id": "abc123",
                    "response": {"weather": "Sunny, 20°C"},
                },
            },
        ]

        result = VertexGeminiConfig._extract_server_side_tool_invocations(parts)

        assert result is not None
        assert len(result) == 1
        assert result[0]["tool_type"] == "GOOGLE_SEARCH_WEB"
        assert result[0]["id"] == "abc123"
        assert result[0]["args"] == {"queries": ["weather Buenos Aires"]}
        assert result[0]["response"] == {"weather": "Sunny, 20°C"}
        assert result[0]["thought_signature"] == "sig_call_1"
        assert result[0]["response_thought_signature"] == "sig_resp_1"

    def test_orphan_response_signature_extraction(self):
        """Orphan toolResponse is captured and has response_thought_signature set."""
        parts: List[HttpxPartType] = [
            {
                "thoughtSignature": "sig_resp_1",
                "toolResponse": {
                    "toolType": "GOOGLE_SEARCH_WEB",
                    "id": "orphan123",
                    "response": {"result": "some response"},
                },
            },
        ]

        result = VertexGeminiConfig._extract_server_side_tool_invocations(parts)

        assert result is not None
        assert len(result) == 1
        assert result[0]["id"] == "orphan123"
        assert result[0]["response"] == {"result": "some response"}
        assert result[0]["response_thought_signature"] == "sig_resp_1"


# --- Input re-injection tests ---


class TestReInjectServerSideToolInvocations:
    """Test that server_side_tool_invocations are re-injected into Gemini parts."""

    def test_roundtrip_single_invocation(self):
        """Server-side invocations from assistant message are converted back to Gemini parts."""
        messages = [
            {"role": "user", "content": "What's the weather?"},
            {
                "role": "assistant",
                "content": "It's sunny in Buenos Aires.",
                "provider_specific_fields": {
                    "server_side_tool_invocations": [
                        {
                            "tool_type": "GOOGLE_SEARCH_WEB",
                            "id": "abc123",
                            "args": {"queries": ["weather Buenos Aires"]},
                            "response": {"weather": "Sunny, 20°C"},
                            "thought_signature": "sig_abc",
                        }
                    ]
                },
            },
            {"role": "user", "content": "Thanks!"},
        ]

        contents = gemini_convert_messages_with_history(messages)

        # Find the model turn
        model_turn = [c for c in contents if c["role"] == "model"]
        assert len(model_turn) == 1

        parts = model_turn[0]["parts"]
        # Should have: text part + toolCall part + toolResponse part
        tool_call_parts = [p for p in parts if "toolCall" in p]
        tool_response_parts = [p for p in parts if "toolResponse" in p]

        assert len(tool_call_parts) == 1
        assert tool_call_parts[0]["toolCall"]["toolType"] == "GOOGLE_SEARCH_WEB"
        assert tool_call_parts[0]["toolCall"]["id"] == "abc123"
        assert tool_call_parts[0]["toolCall"]["args"] == {
            "queries": ["weather Buenos Aires"]
        }
        assert tool_call_parts[0]["thoughtSignature"] == "sig_abc"

        assert len(tool_response_parts) == 1
        assert tool_response_parts[0]["toolResponse"]["id"] == "abc123"
        assert tool_response_parts[0]["toolResponse"]["toolType"] == "GOOGLE_SEARCH_WEB"
        assert tool_response_parts[0]["toolResponse"]["response"] == {
            "weather": "Sunny, 20°C"
        }

    def test_roundtrip_single_invocation_with_different_signatures(self):
        """Server-side invocations with different signatures for call and response."""
        messages = [
            {"role": "user", "content": "What's the weather?"},
            {
                "role": "assistant",
                "content": "It's sunny in Buenos Aires.",
                "provider_specific_fields": {
                    "server_side_tool_invocations": [
                        {
                            "tool_type": "GOOGLE_SEARCH_WEB",
                            "id": "abc123",
                            "args": {"queries": ["weather Buenos Aires"]},
                            "response": {"weather": "Sunny, 20°C"},
                            "thought_signature": "sig_call",
                            "response_thought_signature": "sig_resp",
                        }
                    ]
                },
            },
            {"role": "user", "content": "Thanks!"},
        ]

        contents = gemini_convert_messages_with_history(messages)

        model_turn = [c for c in contents if c["role"] == "model"]
        assert len(model_turn) == 1

        parts = model_turn[0]["parts"]
        tool_call_parts = [p for p in parts if "toolCall" in p]
        tool_response_parts = [p for p in parts if "toolResponse" in p]

        assert len(tool_call_parts) == 1
        assert tool_call_parts[0]["thoughtSignature"] == "sig_call"

        assert len(tool_response_parts) == 1
        assert tool_response_parts[0]["thoughtSignature"] == "sig_resp"

    def test_roundtrip_orphan_response_signature(self):
        """Orphan response signature is preserved and re-injected into toolResponse part."""
        messages = [
            {"role": "user", "content": "What's the weather?"},
            {
                "role": "assistant",
                "content": "It's sunny in Buenos Aires.",
                "provider_specific_fields": {
                    "server_side_tool_invocations": [
                        {
                            "tool_type": "GOOGLE_SEARCH_WEB",
                            "id": "orphan123",
                            "response": {"result": "some response"},
                            "response_thought_signature": "sig_orphan_resp",
                        }
                    ]
                },
            },
            {"role": "user", "content": "Thanks!"},
        ]

        contents = gemini_convert_messages_with_history(messages)

        model_turn = [c for c in contents if c["role"] == "model"]
        assert len(model_turn) == 1

        parts = model_turn[0]["parts"]
        tool_response_parts = [p for p in parts if "toolResponse" in p]

        assert len(tool_response_parts) == 1
        assert tool_response_parts[0]["thoughtSignature"] == "sig_orphan_resp"

    def test_no_invocations_no_extra_parts(self):
        """Without server_side_tool_invocations, no extra parts are added."""
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "Bye"},
        ]

        contents = gemini_convert_messages_with_history(messages)
        model_turn = [c for c in contents if c["role"] == "model"]
        assert len(model_turn) == 1

        parts = model_turn[0]["parts"]
        assert len(parts) == 1
        assert "text" in parts[0]
        assert "toolCall" not in parts[0]


def test_chat_response_carries_server_side_tool_invocations():
    from literllm.providers.gemini import chat_response

    payload = {
        "candidates": [{"content": {"role": "model", "parts": [
            {"toolCall": {"toolType": "GOOGLE_SEARCH_WEB", "id": "a", "args": {"queries": ["q"]}}, "thoughtSignature": "s1"},
            {"toolResponse": {"toolType": "GOOGLE_SEARCH_WEB", "id": "a", "response": {"r": 1}}},
            {"text": "done"},
        ]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
    }
    message = chat_response("gemini-3-flash-preview", payload).choices[0].message
    assert message.content == "done"
    assert message.provider_specific_fields["server_side_tool_invocations"] == [
        {"tool_type": "GOOGLE_SEARCH_WEB", "id": "a", "args": {"queries": ["q"]}, "thought_signature": "s1", "response": {"r": 1}}
    ]
