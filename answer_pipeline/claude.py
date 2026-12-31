"""The only file that knows which model writes the answers and how to reach it."""

from collections.abc import Callable

import anthropic
from anthropic.types import ContentBlockParam, Message
from dotenv import load_dotenv

MODEL = "claude-sonnet-5-6"
MAX_TOKENS = 8000  # thinking counts too, so this is far more than an answer needs

Ask = Callable[[str, list[ContentBlockParam]], Message]


def load_model(model: str = MODEL) -> Ask:
    """Uses ANTHROPIC_API_KEY from the environment or .env, or else the sign-in from `ant auth login`."""
    load_dotenv()
    client = anthropic.Anthropic()
    if not (client.api_key or client.auth_token or client.credentials):  # the library only notices on the first call
        raise RuntimeError("not signed in to Claude, run `ant auth login` or put ANTHROPIC_API_KEY in .env")

    def ask(system: str, content: list[ContentBlockParam]) -> Message:
        return client.messages.create(
            model=model, max_tokens=MAX_TOKENS, system=system, messages=[{"role": "user", "content": content}]
        )

    return ask
