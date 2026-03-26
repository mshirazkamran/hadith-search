"""Gemini provider module.

Exposes a single async helper ``call_gemini`` used by ``llm_service``.
The singleton client is initialised once at import time.
"""

import logging
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.models.llm_response_model import LLMResponse

load_dotenv("./.env")

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Singleton client
# ---------------------------------------------------------------------------

_client: genai.Client | None = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY environment variable is not set.")
        _client = genai.Client(api_key=api_key)
    return _client


# ---------------------------------------------------------------------------
# Provider function
# ---------------------------------------------------------------------------


async def call_gemini(
    system_prompt: str,
    user_message: str,
) -> LLMResponse:
    """Call Gemini and return a parsed :class:`LLMResponse`.

    Raises any exception to the caller (``llm_service``) for handling.
    """
    model_id = os.environ.get("GEMINI_LLM_MODEL", "gemini-3.1-flash-lite-preview")
    client = _get_client()

    response = await client.aio.models.generate_content(
        model=model_id,
        contents=user_message,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=LLMResponse,
            temperature=0.2,
        ),
    )
    return response.parsed
