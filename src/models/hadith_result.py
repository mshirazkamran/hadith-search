from pydantic import BaseModel


class HadithResult(BaseModel):
    original_id: int | None = None
    chunk_id: int | None = None
    reference: str | None = None
    narrator: str | None = None
    chunk_text: str | None = None
    complete_english_text: str | None = None
    score: float | None = None
