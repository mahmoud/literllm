from literllm.providers.gemini import convert_messages


def _messages_with_text_assistant_between_tool_call_and_result():
    return [
        {"role": "user", "content": "list the files"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_abc123", "type": "function", "function": {"name": "shell", "arguments": '{"command": ["ls"]}'}}
            ],
        },
        {"role": "assistant", "content": "Running the command now."},
        {"role": "tool", "tool_call_id": "call_abc123", "content": "math.py"},
    ]


def test_tool_result_matches_tool_call_with_text_assistant_in_between():
    contents = convert_messages(_messages_with_text_assistant_between_tool_call_and_result(), "gemini-2.5-flash")
    function_responses = [
        part["function_response"]
        for content in contents
        for part in content["parts"]
        if isinstance(part, dict) and part.get("function_response")
    ]
    assert function_responses, f"expected a functionResponse part, got: {contents}"
    assert function_responses[0]["name"] == "shell"
