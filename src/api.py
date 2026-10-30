"""Local HTTP API: the search and answer commands over HTTP."""

import functools
import threading

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src.config import DEFAULT_K
from src.generation.generator import Generator
from src.io_utils import RagError
from src.models import MinimalAnswer, MinimalSearchResults
from src.retrieval.retriever import Method, Retriever


class QueryRequest(BaseModel):
    """Body of /search and /answer."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1)
    k: int = Field(default=DEFAULT_K, gt=0, strict=True)
    method: Method = "bm25"


def create_app(retriever: Retriever, model_name: str) -> FastAPI:
    """Build the API around a loaded index.

    Args:
        retriever: Loaded index, kept in memory for every request.
        model_name: Model for /answer, loaded on the first call.

    Returns:
        The FastAPI app.
    """
    app = FastAPI(title="RAG against the machine")
    lock = threading.Lock()

    @functools.cache
    def get_generator() -> Generator:
        """Load the model on the first call, then reuse it."""
        return Generator(model_name)

    @app.exception_handler(RagError)
    async def rag_error(request: Request, exc: RagError) -> JSONResponse:
        """Turn a RagError into a 503 with its message."""
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.post("/search")
    def search(request: QueryRequest) -> MinimalSearchResults:
        """Return the top k sources for the query."""
        return MinimalSearchResults(
            question_id="query",
            question=request.query,
            retrieved_sources=retriever.search(request.query, request.k,
                                               request.method),
        )

    @app.post("/answer")
    def answer(request: QueryRequest) -> MinimalAnswer:
        """Retrieve the top k sources and answer the query from them."""
        sources = retriever.search(request.query, request.k, request.method)
        with lock:
            text = get_generator().answer(request.query, sources)
        return MinimalAnswer(
            question_id="query",
            question=request.query,
            retrieved_sources=sources,
            answer=text,
        )

    return app
