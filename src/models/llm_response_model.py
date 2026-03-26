from pydantic import BaseModel, Field


class LLMResponse(BaseModel):
    found: bool = Field(
        ...,
        description=(
            "True if the user's query relates to a hadith that genuinely exists in "
            "Sahih Bukhari (based on the provided hadith texts). False if the query "
            "is unrelated, too vague, or no matching hadith was returned."
        ),
    )
    llm_response: str = Field(
        ...,
        description=(
            "A concise 1–2 sentence response for the user. If found=True, briefly "
            "confirm the hadith and its key message. If found=False, politely explain "
            "that the query does not appear to be covered in Sahih Bukhari and suggest "
            "what the closest results relate to."
        ),
    )