import os

# Before anything imports litellm: no network fetch at import.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "True")

# No test may reach a provider: drop every key and base URL.
for _var in (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "DEEPGRAM_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_API_BASE",
    "ANTHROPIC_API_BASE",
    "ANTHROPIC_BASE_URL",
    "GEMINI_API_BASE",
    "DEEPGRAM_API_BASE",
    "POSTHOG_API_KEY",
    "POSTHOG_API_URL",
):
    os.environ.pop(_var, None)

import pytest  # noqa: E402

from tests.wire import Wire  # noqa: E402


@pytest.fixture(scope="session")
def _wire_server():
    wire = Wire()
    os.environ["POSTHOG_API_KEY"] = "phc_test"
    os.environ["POSTHOG_API_URL"] = wire.url
    yield wire
    wire.close()


@pytest.fixture
def wire(_wire_server):
    _wire_server.clear()
    _wire_server.reply(json={})
    yield _wire_server
    _wire_server.clear()
