"""Text preprocessing and embedding generation for the complaint classifier."""

from __future__ import annotations

import re

import numpy as np
from sentence_transformers import SentenceTransformer

_MODEL_NAME = "all-MiniLM-L6-v2"
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    """Lazily load the sentence-transformer model (singleton)."""
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def clean_text(text: str) -> str:
    """Clean and normalize a raw complaint string.

    Steps:
        1. Strip HTML tags.
        2. Lowercase.
        3. Remove special characters (keep alphanumeric and spaces).
        4. Normalize whitespace.

    Args:
        text: Raw complaint text.

    Returns:
        Cleaned text string.
    """
    if not isinstance(text, str):
        text = str(text)
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Lowercase
    text = text.lower()
    # Remove special characters — keep letters, digits, spaces
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_embedding(text: str) -> np.ndarray:
    """Generate a 384-dimensional embedding vector for a single text.

    Args:
        text: Input text string (will be cleaned before encoding).

    Returns:
        A (384,) float32 numpy array.
    """
    model = _get_model()
    cleaned = clean_text(text)
    embedding: np.ndarray = model.encode(cleaned, normalize_embeddings=True)
    return embedding.astype(np.float32)


def batch_embed(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Embed a list of texts efficiently using batching.

    Args:
        texts: List of raw text strings.
        batch_size: Number of texts per encoding batch.

    Returns:
        A (N, 384) float32 numpy array where N = len(texts).
    """
    model = _get_model()
    cleaned = [clean_text(t) for t in texts]
    embeddings: np.ndarray = model.encode(
        cleaned,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embeddings.astype(np.float32)
