"""Tokenizer used for both indexing and search."""

import bm25s


def tokenize(texts: list[str]) -> list[list[str]]:
    """Lowercase and split texts into words, without stopwords.

    Args:
        texts: Texts to tokenize.

    Returns:
        One token list per text.
    """
    tokens = bm25s.tokenize(texts, stopwords="en", return_ids=False,
                            show_progress=False)
    return [list(words) for words in tokens]
