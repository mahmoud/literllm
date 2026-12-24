"""Ported from litellm tests/unit/llms/anthropic/test_message_sanitization.py.

literllm has no ``modify_params``; it converts as litellm does with the default
(``modify_params = False``). The ``sanitize_messages_for_tool_calling`` cases,
which only run under ``modify_params = True``, are not ported.
"""

import copy
import json

import pytest

from literllm.providers.anthropic import EMPTY_TEXT_PLACEHOLDER as PLACEHOLDER
from literllm.providers.anthropic import _convert_messages


def _pt(messages, model):
    return _convert_messages(model, messages)[1]


class TestMessageSanitization:
    def test_anthropic_messages_pt_integration(self):
        """
        Test that sanitization is integrated into anthropic_messages_pt
        """

        messages = [
            {"role": "user", "content": "What is the weather in Nashik?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "toolu_01Kus2cC3ydjBW7UK4GJqBP4",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location": "Nashik, India"}',
                        },
                    }
                ],
            },
        ]

        # This should not raise an error and should add dummy tool result
        result = _pt(messages, "claude-sonnet-4-5")

        # Should have at least 2 messages (user and assistant)
        # The tool result will be merged into user content
        assert len(result) >= 2
        assert result[0]["role"] == "user"
        assert result[1]["role"] == "assistant"

    def test_empty_string_content_sanitized_without_modify_params(self, monkeypatch):
        """
        Regression: An empty user message ({"role": "user", "content": ""}) must
        be rewritten to a non-empty placeholder *before* it reaches Anthropic,
        even when litellm.modify_params is False. Otherwise Anthropic returns:
            "messages: text content blocks must be non-empty"
        Reproduces a real failure from the pr-review agent (pydantic-ai).
        """

        messages = [
            {"role": "user", "content": "First message"},
            {"role": "user", "content": "please review this"},
            {"role": "user", "content": ""},
        ]

        result = _pt(messages, "claude-sonnet-4-5")

        # All three user messages get merged into one user turn for Anthropic.
        assert len(result) == 1
        assert result[0]["role"] == "user"
        text_blocks = [b for b in result[0]["content"] if isinstance(b, dict) and b.get("type") == "text"]
        assert len(text_blocks) == 3
        # No text block may be empty — that's the contract Anthropic enforces.
        for block in text_blocks:
            assert block["text"].strip() != ""
        assert text_blocks[2]["text"] == ("[System: Empty message content sanitised to satisfy protocol]")

    def test_empty_text_block_in_list_content_sanitized(self, monkeypatch):
        """
        Same regression for the list-of-blocks form:
            {"role": "user", "content": [{"type": "text", "text": ""}]}
        Empty text *blocks* must be rewritten too, regardless of modify_params.
        """

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "real content"},
                    {"type": "text", "text": ""},
                    {"type": "text", "text": "  \n  "},
                ],
            },
        ]

        result = _pt(messages, "claude-sonnet-4-5")

        assert len(result) == 1
        text_blocks = [b for b in result[0]["content"] if isinstance(b, dict) and b.get("type") == "text"]
        assert len(text_blocks) == 3
        assert text_blocks[0]["text"] == "real content"
        for block in text_blocks[1:]:
            assert block["text"].strip() != ""

    def test_non_empty_content_unchanged_without_modify_params(self, monkeypatch):
        """
        Sanity check: when nothing is empty, the messages flow through unchanged
        even with modify_params disabled.
        """

        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
            {"role": "user", "content": "How are you?"},
        ]

        result = _pt(messages, "claude-sonnet-4-5")

        # Two user turns + one assistant turn (alternation preserved).
        assert len(result) == 3
        assert result[0]["content"][0]["text"] == "Hello"
        assert result[1]["content"][0]["text"] == "Hi there"
        assert result[2]["content"][0]["text"] == "How are you?"

    @pytest.mark.parametrize("modify_params", [False])
    @pytest.mark.parametrize(
        "empty_content",
        [None, "", "   \n  \t  ", [], [{"type": "text", "text": ""}]],
        ids=["none", "empty_str", "whitespace_str", "empty_list", "empty_text_block"],
    )
    def test_tool_call_only_assistant_turn_never_gets_placeholder(self, monkeypatch, modify_params, empty_content):
        """
        Regression for the placeholder leaking into tool-call-only assistant turns.

        An OpenAI-format assistant turn that carries tool_calls but no text is the normal
        shape emitted by coding agents. Anthropic accepts an assistant turn whose content
        is just tool_use, so there is nothing to substitute; injecting the placeholder made
        it look like the assistant had said it, and the model echoed it on later turns.
        """

        messages = [
            {"role": "user", "content": "list the files"},
            {
                "role": "assistant",
                "content": empty_content,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "run_bash", "arguments": '{"cmd": "ls"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "a.txt"},
        ]

        result = _pt(messages, "claude-sonnet-4-6")

        assistant_turns = [m for m in result if m["role"] == "assistant"]
        assert len(assistant_turns) == 1
        blocks = assistant_turns[0]["content"]

        assert [b["type"] for b in blocks] == ["tool_use"]
        assert blocks[0]["id"] == "call_1"
        assert blocks[0]["name"] == "run_bash"

        assert PLACEHOLDER not in json.dumps(result)

    def test_empty_text_dropped_alongside_non_text_blocks(self):
        """
        An assistant turn already carrying a non-text block has enough content for
        Anthropic once the empty text block is dropped, so the placeholder must not be
        substituted in its place.
        """

        message = {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "  "},
                {"type": "thinking", "thinking": "weighing options", "signature": "sig"},
            ],
        }

        sanitized = _pt([{"role": "user", "content": "hi"}, message], "claude-sonnet-4-6")[1]

        assert [b["type"] for b in sanitized["content"]] == ["thinking"]
        assert PLACEHOLDER not in json.dumps(sanitized)

    @pytest.mark.parametrize(
        "sibling_block",
        [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "redacted_thinking", "data": "opaque"},
        ],
        ids=["signed_empty_thinking", "redacted_thinking"],
    )
    def test_empty_text_dropped_alongside_kept_thinking_block(self, sibling_block):
        """
        The converter keeps signed thinking blocks even with empty text, and keeps
        redacted_thinking blocks, so the turn still reaches Anthropic without the
        empty text and the placeholder must not be substituted.
        """

        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "text", "text": "  "}, sibling_block]},
            {"role": "user", "content": "and now?"},
        ]

        result = _pt(messages, "claude-sonnet-4-6")

        assert [m["role"] for m in result] == ["user", "assistant", "user"]
        assert [b["type"] for b in result[1]["content"]] == [sibling_block["type"]]
        assert PLACEHOLDER not in json.dumps(result)

    def test_placeholder_kept_when_only_tool_call_is_dropped_tool_search(self, monkeypatch):
        """
        A tool search call whose result is not replayed is dropped by the converter, so
        it does not count as content: the empty text keeps its placeholder instead of
        the assistant turn vanishing from the request. modify_params stays off so no
        dummy tool result answers the call and keeps it.
        """

        messages = [
            {"role": "user", "content": "find a tool"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "srvtoolu_1",
                        "type": "function",
                        "function": {"name": "tool_search_tool_regex", "arguments": '{"query": "x"}'},
                    }
                ],
            },
            {"role": "user", "content": "go on"},
        ]

        result = _pt(messages, "claude-sonnet-4-6")

        assert [m["role"] for m in result] == ["user", "assistant", "user"]
        assert result[1]["content"] == [{"type": "text", "text": PLACEHOLDER}]

    @pytest.mark.parametrize(
        "sibling_block",
        [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}},
            {"type": "thinking", "thinking": ""},
            {"type": "redacted_thinking", "data": "  "},
            {"type": "unknown_future_block"},
            {"no_type_key": "malformed"},
        ],
        ids=["image_url", "unsignable_thinking", "blank_redacted_thinking", "unknown_type", "missing_type"],
    )
    def test_empty_text_kept_when_sibling_block_would_not_survive(self, sibling_block):
        """
        Dropping empty text is only safe when something else in the turn actually reaches
        Anthropic. Blocks the assistant conversion discards (assistant-side images,
        signature-less thinking, unrecognised types) would leave an empty turn that gets
        dropped from the request entirely, so the placeholder has to stay.
        """

        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "text", "text": "  "}, sibling_block]},
            {"role": "user", "content": "and now?"},
        ]

        result = _pt(messages, "claude-haiku-4-5")

        assert [m["role"] for m in result] == ["user", "assistant", "user"]
        assert PLACEHOLDER in json.dumps(result)

    def test_assistant_text_preserved_alongside_tool_calls(self):
        """
        Dropping empty text must not drop real text: an assistant turn that says something
        *and* calls a tool keeps both blocks.
        """

        messages = [
            {"role": "user", "content": "list the files"},
            {
                "role": "assistant",
                "content": "Let me check.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "run_bash", "arguments": '{"cmd": "ls"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "a.txt"},
        ]

        result = _pt(messages, "claude-sonnet-4-6")

        assistant_turns = [m for m in result if m["role"] == "assistant"]
        blocks = assistant_turns[0]["content"]

        assert [b["type"] for b in blocks] == ["text", "tool_use"]
        assert blocks[0]["text"] == "Let me check."
        assert PLACEHOLDER not in json.dumps(result)

    @pytest.mark.parametrize(
        "messages",
        [
            [{"role": "user", "content": ""}],
            [{"role": "user", "content": [{"type": "text", "text": "  "}]}],
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": ""}],
        ],
        ids=["user_str", "user_block", "assistant_without_tool_calls"],
    )
    def test_placeholder_still_used_when_turn_would_be_empty(self, messages):
        """
        The placeholder is still required where dropping the empty text would leave the
        turn with no content at all, which Anthropic also rejects.
        """

        result = _pt(messages, "claude-sonnet-4-6")

        assert PLACEHOLDER in json.dumps(result)
        for message in result:
            assert message["content"]

    def test_no_empty_text_block_or_content_reaches_anthropic(self):
        """
        The invariant Anthropic actually enforces, over a conversation mixing every shape:
        no empty content list and no empty text block may survive the conversion.
        """

        messages = [
            {"role": "user", "content": ""},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "run_bash", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "out"},
            {"role": "assistant", "content": [{"type": "text", "text": "   "}]},
            {"role": "user", "content": [{"type": "text", "text": "thanks"}]},
        ]

        result = _pt(messages, "claude-sonnet-4-6")

        for message in result:
            content = message["content"]
            assert content
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    assert block["text"].strip()

    def test_sanitization_does_not_mutate_caller_messages(self):
        """
        Callers reuse their message list across retries and fallbacks, so sanitization has
        to stay copy-on-write.
        """

        messages = [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "run_bash", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "out"},
        ]
        before = copy.deepcopy(messages)

        _pt(messages, "claude-sonnet-4-6")

        assert messages == before
