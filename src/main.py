from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from src.models import HadithResult, SearchResponse
from src.services.llm_service import validate_hadiths
from src.services.qdrant_search import search

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-warm the embedder and Qdrant client at startup."""
    from src.services.qdrant_search import _get_client, _get_embedder
    _get_embedder()
    _get_client()
    yield


app = FastAPI(
    title="Hadith Search API",
    description=(
        "Semantic search over Sahih Bukhari using Qdrant as the vector database, "
        "FastEmbed for embeddings, and Gemini for result validation."
    ),
    version="0.0.2",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://thehadith.netlify.app",
        "http://localhost:3000",
        "http://localhost:5173",
    ],
    allow_methods=["GET"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    return {
        "status": "working"
    }

@app.get(
    "/api/v1/search",
    summary="Semantic hadith search",
    description=(
        "Search for hadiths using semantic (vector) similarity. "
        "Returns up to `top_k` ranked results from Qdrant, plus a Gemini-powered "
        "validation that indicates whether the query is genuinely found in Sahih Bukhari."
    ),
)
async def search_hadiths(
    query: str = Query(..., description="Natural language search query"),
    top_k: int = Query(5, ge=3, le=10, description="Number of results to return"),
) -> SearchResponse:
    """Return the top-k semantically similar hadiths and an LLM validation."""
    # 1. Qdrant vector search
    try:
        raw_results = search(query=query, top_k=top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Search error: {exc}") from exc

    # 2. Gemini validation (async, non-blocking)
    try:
        gemini = await validate_hadiths(query=query, hits=raw_results)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Validation error: {exc}") from exc

    # 3. Build and return the final response
    results = [HadithResult(**hit) for hit in raw_results]
    return SearchResponse(
        found=gemini.found,
        llm_response=gemini.llm_response,
        results=results,
    )
