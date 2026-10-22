"""Recall@k of search results against a ground truth dataset."""

from src.models import (AnsweredQuestion, MinimalSearchResults, MinimalSource,
                        RagDataset)

MIN_IOU = 0.05
RECALL_KS = (1, 3, 5, 10)


def iou(a: MinimalSource, b: MinimalSource) -> float:
    """Return the intersection over union of two character spans.

    Args:
        a: First span.
        b: Second span.

    Returns:
        0.0 for different files or no overlap, 1.0 for the same span.
    """
    if a.file_path != b.file_path:
        return 0.0
    inter = (min(a.last_character_index, b.last_character_index)
             - max(a.first_character_index, b.first_character_index))
    if inter <= 0:
        return 0.0
    union = (max(a.last_character_index, b.last_character_index)
             - min(a.first_character_index, b.first_character_index))
    return inter / union


def question_recall(expected: list[MinimalSource],
                    retrieved: list[MinimalSource], k: int) -> float:
    """Return the share of expected sources found in the top k results.

    Args:
        expected: Ground truth sources, not empty.
        retrieved: Retrieved sources, best first.
        k: Number of results that are looked at.

    Returns:
        The recall between 0.0 and 1.0.
    """
    top = retrieved[:k]
    found = sum(
        1 for source in expected
        if any(iou(source, result) >= MIN_IOU for result in top)
    )
    return found / len(expected)


def recall_at_k(results: list[MinimalSearchResults], dataset: RagDataset,
                ks: list[int]) -> tuple[dict[int, float], int, int]:
    """Average the recall over all answered questions of the dataset.

    A question without a search result counts as recall 0.

    Args:
        results: Search results, matched to the dataset by question_id.
        dataset: Ground truth dataset.
        ks: Values of k to compute.

    Returns:
        Recall per k, number of evaluated questions and number of
        questions without a search result.
    """
    by_id = {result.question_id: result for result in results}
    questions = [q for q in dataset.rag_questions
                 if isinstance(q, AnsweredQuestion) and q.sources]
    totals = {k: 0.0 for k in ks}
    missing = 0
    for question in questions:
        result = by_id.get(question.question_id)
        if result is None:
            missing += 1
            continue
        for k in ks:
            totals[k] += question_recall(question.sources,
                                         result.retrieved_sources, k)
    count = len(questions)
    recalls = {k: totals[k] / count if count else 0.0 for k in ks}
    return recalls, count, missing
