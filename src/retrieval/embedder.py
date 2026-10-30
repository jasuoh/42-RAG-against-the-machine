"""Sentence embeddings, shared by the indexer and the retriever."""

from typing import TYPE_CHECKING

import numpy as np

from src.config import EMBED_BATCH_SIZE
from src.io_utils import RagError, use_local_hf_cache

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def load_embedder(model_name: str) -> "SentenceTransformer":
    """Load the sentence embedding model on the CPU.

    Args:
        model_name: Hugging Face name of the model.

    Returns:
        The model.
    """
    use_local_hf_cache()
    # imported here because it loads torch, BM25 search doesn't need it
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RagError(f"Missing dependency: {exc}") from exc
    try:
        return SentenceTransformer(model_name, device="cpu")
    except (OSError, ValueError) as exc:
        raise RagError(f"Cannot load the embedding model {model_name}: "
                       f"{exc}") from exc


def embed(model: "SentenceTransformer", texts: list[str],
          show_progress: bool = False) -> np.ndarray:
    """Embed every text into a unit length vector.

    Args:
        model: The embedding model.
        texts: Texts to embed.
        show_progress: Show a tqdm progress bar.

    Returns:
        Float32 matrix, row i is the vector of texts[i].
    """
    # unit vectors: a dot product is then the cosine similarity
    vectors = model.encode(texts, batch_size=EMBED_BATCH_SIZE,
                           normalize_embeddings=True, convert_to_numpy=True,
                           show_progress_bar=show_progress)
    return np.asarray(vectors, dtype=np.float32)
