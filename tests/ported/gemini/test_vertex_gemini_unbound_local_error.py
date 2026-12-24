from literllm.providers.gemini import chat_response


def test_process_candidates_unbound_local_error_fix():
    payload = {
        "candidates": [{"content": {"role": "model"}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 0, "totalTokenCount": 1},
    }
    response = chat_response("gemini-2.5-flash", payload)
    assert response.choices[0].finish_reason == "stop"
    assert response.choices[0].message.content is None
