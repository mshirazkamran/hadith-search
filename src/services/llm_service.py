"""LLM orchestration service.

Tries Gemini first. Falls back to Groq automatically on a 429 rate-limit
or 503 unavailable error. All other exceptions return a graceful offline response.
"""

import logging
from typing import Any

from google.genai.errors import ClientError

from src.models.llm_response_model import LLMResponse
from src.services.gemini_service import call_gemini
from src.services.groq_service import call_groq

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt (shared by both providers)
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are a hadith verification assistant for a Sahih Bukhari search app.

Your task is to evaluate whether the user's query is answered by any of the
hadith texts retrieved from the database.

Rules:
- ONLY consider Sahih Bukhari ahadith that are given to you; it's the only book this app supports.
- Set `found` to true ONLY when at least one of the provided hadiths clearly
  and directly answers or relates to the user's query.
- Set `found` to false when the query is off-topic, about a different book,
  too vague, or the returned hadiths are only loosely related.
- Your `llm_response` must be a single short paragraph (2-3 sentences).
  - If found=true: confirm the hadith is present in Sahih Bukhari and briefly
    state its key message.
  - If found=false: politely inform the user that their query does not appear
    to be in Sahih Bukhari and give a one-line hint about what the closest
    results are about (based on the provided texts).
- Do not mention hadith numbers or collection references in your llm_response;
  keep it natural and user-friendly.
"""

_OFFLINE_RESPONSE = LLMResponse(
    found=False,
    llm_response=(
        "The search returned the closest matching hadiths from Sahih Bukhari. "
        "AI validation is temporarily unavailable."
    ),
)

# ---------------------------------------------------------------------------
# Message builder
# ---------------------------------------------------------------------------


def _build_user_message(query: str, hits: list[dict[str, Any]]) -> str:
    hadith_snippets = "\n\n".join(
        f"[Hadith {i + 1}]\n"
        f"Reference: {h.get('reference', 'N/A')}\n"
        f"Text: {h.get('complete_english_text') or h.get('chunk_text') or 'N/A'}"
        for i, h in enumerate(hits)
    )
    return (
        f"User query: {query}\n\n"
        f"Retrieved hadiths from Sahih Bukhari:\n\n"
        f"{hadith_snippets}"
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def validate_hadiths(
    query: str,
    hits: list[dict[str, Any]],
) -> LLMResponse:
    """Validate whether *query* is answered by *hits*.

    Calls Gemini first. Falls back to Groq on a 429 rate-limit response.
    Returns a safe offline :class:`LLMResponse` on any other failure.
    """
    user_message = _build_user_message(query, hits)

    try:
        return await call_gemini(
            system_prompt=_SYSTEM_PROMPT,
            user_message=user_message,
        )

    except ClientError as exc:
        if exc.status_code in (429, 503):
            logger.info(
                "Gemini returned %s; falling back to Groq.", exc.status_code
            )
        else:
            logger.warning("Gemini ClientError (non-retryable): %s", exc)
            return _OFFLINE_RESPONSE

    except Exception as exc:
        # 503 UNAVAILABLE surfaces as a plain Exception from the SDK.
        # Fall through to attempt Groq rather than returning offline immediately.
        logger.warning("Gemini call failed: %s – attempting Groq fallback.", exc)

    # --- Groq fallback (reached from both except branches above) ---
    try:
        return await call_groq(
            system_prompt=_SYSTEM_PROMPT,
            user_message=user_message,
        )
    except Exception as groq_exc:
        logger.warning("Groq fallback also failed: %s", groq_exc)
        return _OFFLINE_RESPONSE
