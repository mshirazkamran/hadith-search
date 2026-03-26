"""Groq provider module.

Exposes a single async helper ``call_groq`` used by ``llm_service``.
The singleton client is initialised once at import time.
"""

import json
import logging
import os

from dotenv import load_dotenv
from groq import AsyncGroq

from src.models.llm_response_model import LLMResponse

load_dotenv("./.env")

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Singleton client
# ---------------------------------------------------------------------------

_client: AsyncGroq | None = None


def _get_client() -> AsyncGroq:
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY environment variable is not set.")
        _client = AsyncGroq(api_key=api_key)
    return _client


# ---------------------------------------------------------------------------
# Provider function
# ---------------------------------------------------------------------------


async def call_groq(
    system_prompt: str,
    user_message: str,
) -> LLMResponse:
    """Call Groq compound-beta with structured JSON output.

    Raises :class:`groq.RateLimitError` on HTTP 429 so the orchestrator can
    fall back to Gemini. All other Groq exceptions propagate as-is.
    """
    client = _get_client()

    model_id = os.environ.get("GROQ_LLM_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")
    client = _get_client()

    response = await client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        temperature=0.2,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "hadith_validation",
                "strict": False,
                "schema": LLMResponse.model_json_schema(),
            },
        },
    )

    raw = response.choices[0].message.content or "{}"
    return LLMResponse.model_validate(json.loads(raw))
