from pydantic import BaseModel, Field

from src.models.hadith_result import HadithResult


class SearchResponse(BaseModel):
    found: bool = Field(
        ...,
        description="True if the user query matches a hadith in Sahih Bukhari.",
    )
    llm_response: str = Field(
        ...,
        description="A short Gemini generated explanation of the search result.",
    )
    results: list[HadithResult] = Field(
        ...,
        min_length=0,
        max_length=10,
        description="Top Qdrant matched hadiths (always returned, even if found=False).",
    )