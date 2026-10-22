"""Pydantic models exchanged between the stages of the RAG pipeline."""

import uuid
from typing import List, Literal

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """A character span inside one file of the corpus."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """A question without ground truth."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with its reference sources and answer."""

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset of questions, answered or not."""

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """The sources retrieved for one question."""

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """The sources retrieved for one question and the generated answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """Output of the search_dataset command."""

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Output of the answer_dataset command."""

    search_results: List[MinimalAnswer]
    k: int


class IndexMeta(BaseModel):
    """Summary of an index, saved next to it."""

    max_chunk_size: int
    num_files: int
    num_chunks: int
    skipped_files: List[str]


class Chunk(BaseModel):
    """A piece of a corpus file, stored in the index.

    ``text`` is always ``file_content[start:end]``, so the span can be
    returned to the grader unchanged.
    """

    chunk_id: str
    file_path: str
    start: int
    end: int
    kind: Literal["code", "doc"]
    text: str

    def to_source(self) -> MinimalSource:
        """Convert the chunk to the source format expected by the grader.

        Returns:
            The chunk's file path and character span.
        """
        return MinimalSource(
            file_path=self.file_path,
            first_character_index=self.start,
            last_character_index=self.end,
        )
