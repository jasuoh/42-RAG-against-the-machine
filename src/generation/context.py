"""Choosing the source texts that go into the prompt."""

from typing import Callable

from src.models import MinimalSource

SourceText = tuple[MinimalSource, str]


def read_source_text(source: MinimalSource,
                     cache: dict[str, str | None]) -> str | None:
    """Read the text of a source from its file.

    Args:
        source: File path and character span.
        cache: Already read files, None for unreadable ones.

    Returns:
        The text, or None if the file or span is not usable.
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


def select_context(sources: list[MinimalSource],
                   count_tokens: Callable[[str], int],
                   token_budget: int, max_sources: int,
                   cache: dict[str, str | None]) -> list[SourceText]:
    """Take the best sources that fit into the token budget.

    Args:
        sources: Retrieved sources, best first.
        count_tokens: Counts the model tokens of a text.
        token_budget: Max number of context tokens.
        max_sources: Max number of sources.
        cache: File cache, see read_source_text.

    Returns:
        The chosen sources with their text.
    """
    selected: list[SourceText] = []
    used = 0
    for source in sources:
        if len(selected) >= max_sources:
            break
        text = read_source_text(source, cache)
        if text is None:
            continue
        tokens = count_tokens(text)
        # skip it, a shorter one later might still fit
        if used + tokens > token_budget:
            continue
        selected.append((source, text))
        used += tokens
    return selected
