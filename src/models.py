"""Pydantic models used by the pipeline."""

import uuid
from typing import Literal

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """Character span inside a corpus file."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """Question without ground truth."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Question with its sources and answer."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Dataset of questions."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Retrieved sources for one question."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Retrieved sources and generated answer for one question."""

    answer: str


class StudentSearchResults(BaseModel):
    """Output of search_dataset."""

    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Output of answer_dataset."""

    search_results: list[MinimalAnswer]
    k: int


class IndexMeta(BaseModel):
    """Info about an index, saved next to it."""

    max_chunk_size: int
    num_files: int
    num_chunks: int
    skipped_files: list[str]
    # None when the index has no embeddings
    embed_model: str | None = None
    # file path -> sha256 of its content, to find changed files
    file_hashes: dict[str, str] = Field(default_factory=dict)


class Chunk(BaseModel):
    """Piece of a corpus file. text is always content[start:end]."""

    chunk_id: str
    file_path: str
    start: int
    end: int
    kind: Literal["code", "doc"]
    text: str

    def to_source(self) -> MinimalSource:
        """Return the chunk as a MinimalSource."""
        return MinimalSource(
            file_path=self.file_path,
            first_character_index=self.start,
            last_character_index=self.end,
        )
