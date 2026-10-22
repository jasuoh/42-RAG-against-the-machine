"""Tokenization shared by indexing and search.

Index and queries must go through the same function, otherwise their
tokens do not match.
"""

from typing import List

import bm25s


def tokenize(texts: List[str]) -> List[List[str]]:
    """Split texts into lowercase word tokens without English stopwords.

    Args:
        texts: The texts to tokenize.

    Returns:
        One list of tokens per text.
    """
    tokens = bm25s.tokenize(texts, stopwords="en", return_ids=False,
                            show_progress=False)
    return [list(words) for words in tokens]
