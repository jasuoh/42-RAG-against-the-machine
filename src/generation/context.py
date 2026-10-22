"""Turning retrieved sources into the text placed in the prompt."""

from typing import Callable, Dict, List, Optional, Tuple

from src.models import MinimalSource

SourceText = Tuple[MinimalSource, str]


def read_source_text(source: MinimalSource,
                     cache: Dict[str, Optional[str]]) -> Optional[str]:
    """Read the text a source points to from the corpus file.

    Search results only store paths and offsets, so the text is sliced
    out of the file again. Files are read with ``newline=""`` to match
    the offsets computed at indexing time.

    Args:
        source: The file path and character span.
        cache: File contents already read, keyed by path. Unreadable
            files are cached as None so they are tried only once.

    Returns:
        The text of the span, or None if the file is unreadable or the
        span is outside the file or empty.
    """
    if source.file_path not in cache:
        try:
            with open(source.file_path, encoding="utf-8",
                      newline="") as handle:
                cache[source.file_path] = handle.read()
        except (OSError, UnicodeDecodeError):
            cache[source.file_path] = None
    content = cache[source.file_path]
    start = source.first_character_index
    end = source.last_character_index
    if content is None or not 0 <= start < end <= len(content):
        return None
    text = content[start:end]
    return text if text.strip() else None


def select_context(sources: List[MinimalSource],
                   count_tokens: Callable[[str], int],
                   token_budget: int, max_sources: int,
                   cache: Dict[str, Optional[str]]) -> List[SourceText]:
    """Pick the best sources that fit in the model's token budget.

    Sources are ranked best first, so they are taken in order. A source
    that does not fit is skipped; a later, shorter one may still fit.

    Args:
        sources: The retrieved sources, best first.
        count_tokens: Returns the number of model tokens of a text.
        token_budget: The maximum number of context tokens.
        max_sources: The maximum number of sources to keep.
        cache: File contents shared between calls, see read_source_text.

    Returns:
        The selected sources with their text, in rank order.
    """
    selected: List[SourceText] = []
    used = 0
    for source in sources:
        if len(selected) >= max_sources:
            break
        text = read_source_text(source, cache)
        if text is None:
            continue
        tokens = count_tokens(text)
        if used + tokens > token_budget:
            continue
        selected.append((source, text))
        used += tokens
    return selected
