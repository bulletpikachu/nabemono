"""Shared Gemini client for responses, affection, images, and reply decisions."""

from src.config import GEMINI_RESPONSE_API_KEY, GOOGLE_API_KEY

_client = None
_response_client = None
_decisions_client = None


def client():
    global _client
    if _client is None:
        from google import genai

        _client = genai.Client(api_key=GOOGLE_API_KEY)
    return _client


def response_client():
    """Gemini client for responses; uses GEMINI_RESPONSE_API_KEY, falling back to GOOGLE_API_KEY."""
    if not GEMINI_RESPONSE_API_KEY:
        return client()
    global _response_client
    if _response_client is None:
        from google import genai

        _response_client = genai.Client(api_key=GEMINI_RESPONSE_API_KEY)
    return _response_client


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


def decisions_client():
    """The Decisions API is only on the Developer API's v1beta."""
    global _decisions_client
    if _decisions_client is None:
        from google import genai

        _decisions_client = genai.Client(api_key=GOOGLE_API_KEY, http_options={"api_version": "v1beta"})
    return _decisions_client


async def decide(model, input, questions, *, client_=None):
    """Ask the Decisions API questions about input; returns the result with its answers."""
    return await (client_ or decisions_client()).aio.decisions.create(
        model=model, input=input, questions=questions,
    )
