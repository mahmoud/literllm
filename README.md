# literllm

> **literllm is a demonstration of [knork](https://github.com/mahmoud/knork)**, a tool to fork, vendor, and agentically maintain a derived dependency. Read the post: [Don't just slopfork, knork!](https://sedimental.org/knork.html)
>
> **literllm is a [knork](https://github.com/mahmoud/knork) of [litellm](https://github.com/BerriAI/litellm)**: litellm's API for four providers (OpenAI, Anthropic, Gemini on Google AI Studio, and Deepgram) on httpx alone. It keeps trailing litellm: upstream changes are triaged on a schedule and every difference is recorded.
> Differences from litellm: [`.knork/literllm/DIVERGENCES.md`](.knork/literllm/DIVERGENCES.md). Scope, policy and history: [`.knork/literllm/README.md`](.knork/literllm/README.md).
> For agents: start at `.knork/literllm/README.md`; the file formats are specified at https://raw.githubusercontent.com/mahmoud/knork/master/docs/spec.md (sections "DIVERGENCES.md" and "README.md").

litellm's API for four providers (OpenAI, Anthropic, Gemini on Google AI
Studio, and Deepgram) with one runtime dependency, `httpx`.

literllm keeps litellm's names, keyword arguments and OpenAI-shaped
responses for chat, transcription, image generation, pricing, limits,
errors and callbacks (with litellm's PostHog logger). It is not a
gateway, router or cache, and it covers no other provider.

```python
import literllm

literllm.callbacks = ["posthog"]  # reads POSTHOG_API_KEY

resp = literllm.completion(
    model="anthropic/claude-haiku-4-5",
    messages=[{"role": "user", "content": "Say hi."}],
    max_tokens=64,
)
print(resp.choices[0].message.content, resp._hidden_params["response_cost"])

text = literllm.transcription(model="deepgram/nova-2", file="speech.ogg").text
```

## Install

literllm is not on PyPI. Depend on it from git, pinned to a full commit
id:

```sh
uv add "literllm @ git+https://github.com/mahmoud/literllm@<commit>"
poetry add "git+https://github.com/mahmoud/literllm.git#<commit>"
```

## Size and import cost

Measured against litellm 1.113.3 on 2026-12-19, each package alone in a
clean Python 3.12 venv (`knork measure`; the last run in
[`.knork/literllm/scorecard.json`](.knork/literllm/scorecard.json)):

| Measure | litellm 1.113.3 | literllm | literllm / litellm |
|---|---|---|---|
| Import time, ms | 1,202.8 | 0.8 | 0.001 |
| Memory after import, MB | 236.1 | 0.4 | 0.002 |
| Modules loaded on import | 3,209 | 7 | 0.002 |
| Installed size with exclusive dependencies, MB | 237.1 | 2.7 | 0.011 |
| Dependencies nothing else needs | 56 | 7 | 0.125 |

`import literllm` loads only its exception and response classes; `httpx`,
the provider code and the price map load on the first call, so the first
call pays for them instead.

An application gets these figures only once nothing else it installs
requires litellm. dspy does up to 3.4.1; from 3.5.0 litellm is an optional
extra of dspy, so an application on literllm and an older dspy still
installs litellm and frees nothing until it upgrades.

## How it stays current

litellm's tests for the parts literllm covers are ported or recorded
with a reason, every call shape runs through both libraries against one
local server and must match, and upstream changes are triaged on a
schedule. See
[`.knork/literllm/README.md`](.knork/literllm/README.md) for the scope,
the policy and the record of every difference from litellm.

## License

MIT. literllm is derived from litellm (MIT outside `litellm/enterprise/`,
none of which is used here); see [LICENSE](LICENSE).
