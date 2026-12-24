import asyncio
import json

import literllm


def _sse(chunks):
    return [json.dumps(c) for c in chunks] + ["[DONE]"]


def test_async_gemini_streaming_tool_call_arguments_are_valid(wire):
    usage = {"promptTokenCount": 5, "candidatesTokenCount": 7, "totalTokenCount": 12}
    args = {"questions": ["What is a bridge?", "How is it designed?", "How is it built?"]}
    wire.reply(
        sse=_sse(
            (
                {"candidates": [{"content": {"parts": [{"functionCall": {"name": "generate_series_of_questions", "args": args}}], "role": "model"}, "index": 0}], "usageMetadata": usage},
                {"candidates": [{"content": {"parts": [], "role": "model"}, "finishReason": "STOP", "index": 0}], "usageMetadata": usage},
            )
        )
    )

    async def run():
        stream = await literllm.acompletion(
            model="gemini/gemini-2.5-flash-lite",
            messages=[
                {"role": "system", "content": "You are an AI assistant"},
                {"role": "user", "content": "Generate three questions about civil engineering."},
            ],
            tools=[{"type": "function", "function": {"name": "generate_series_of_questions", "description": "Generate questions", "parameters": {"type": "object", "properties": {"questions": {"type": "array", "items": {"type": "string"}}}, "required": ["questions"]}}}],
            stream=True,
            api_key="test-gemini-key",
            api_base=wire.url + "/v1beta",
        )
        return [chunk async for chunk in stream]

    chunks = asyncio.run(run())
    tool_calls = [tc for c in chunks for tc in c.choices[0].delta.tool_calls or ()]
    assert len(wire.requests) == 1
    assert wire.requests[0].path == "/v1beta/models/gemini-2.5-flash-lite:streamGenerateContent"
    assert chunks[0].choices[0].delta.role == "assistant"
    assert tuple(c.choices[0].finish_reason for c in chunks) == (None, "tool_calls")
    assert len(tool_calls) == 1
    assert tool_calls[0].function.name == "generate_series_of_questions"
    assert json.loads(tool_calls[0].function.arguments) == args
