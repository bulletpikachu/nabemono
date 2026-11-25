"""Shared Gemini client for the small side jobs: affection, images, and reply decisions."""

from src.config import GOOGLE_API_KEY

_client = None


def client():
    global _client
    if _client is None:
        from google import genai

        _client = genai.Client(api_key=GOOGLE_API_KEY)
    return _client


def generate_config(*, max_output_tokens, thinking_level="MINIMAL", temperature=0.2, json_schema=None):
    from google.genai import types

    extra = {}
    if json_schema is not None:
        # Structured output: the reply is JSON matching this schema.
        extra = {"response_mime_type": "application/json", "response_json_schema": json_schema}
    return types.GenerateContentConfig(
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        thinking_config=types.ThinkingConfig(
            thinking_level=getattr(types.ThinkingLevel, thinking_level),
        ),
        **extra,
    )


async def generate_text(model, contents, *, max_output_tokens, thinking_level="MINIMAL", client_=None,
                        json_schema=None):
    """Run one generate_content call and return its text ('' when there is none)."""
    response = await (client_ or client()).aio.models.generate_content(
        model=model,
        contents=contents,
        config=generate_config(
            max_output_tokens=max_output_tokens, thinking_level=thinking_level, json_schema=json_schema,
        ),
    )
    return (getattr(response, "text", None) or "").strip()
