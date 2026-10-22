"""Prompt for the language model."""

from src.generation.context import SourceText

SYSTEM_PROMPT = (
    "You are an assistant that answers questions about the vLLM codebase "
    "and its documentation.\n"
    "Rules:\n"
    "- Use only the information in the numbered context snippets.\n"
    "- If the snippets do not contain the answer, say that the provided "
    "context does not contain it. Do not guess.\n"
    "- Answer the question directly in a few sentences. Quote exact names "
    "of functions, classes, options or values when they matter.\n"
    "- Mention the file the information comes from."
)

NO_SOURCE_ANSWER = (
    "I could not find any relevant information in the vLLM codebase "
    "to answer this question."
)


def format_context(context: list[SourceText]) -> str:
    """Number the snippets and add their file path.

    Args:
        context: Sources and their text.

    Returns:
        The snippets as one string.
    """
    blocks = []
    for number, (source, text) in enumerate(context, start=1):
        blocks.append(f"[{number}] File: {source.file_path}\n{text.strip()}")
    return "\n\n".join(blocks)


def build_messages(question: str,
                   context: list[SourceText]) -> list[dict[str, str]]:
    """Build the chat messages for a question.

    Args:
        question: The question.
        context: Sources and their text.

    Returns:
        System and user message.
    """
    user = (
        f"Context:\n{format_context(context)}\n\n"
        f"Question: {question}\n"
        "Answer using only the context above."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
