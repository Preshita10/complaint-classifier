"""FAISS-based dense vector retrieval for the complaint classifier."""

from __future__ import annotations

import pickle
from pathlib import Path

import faiss
import numpy as np


def build_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Build a FAISS inner-product index from pre-normalised embeddings.

    Because vectors are L2-normalised, inner product equals cosine similarity.

    Args:
        embeddings: A (N, D) float32 array of normalised embedding vectors.

    Returns:
        A populated faiss.IndexFlatIP ready for querying.
    """
    if embeddings.dtype != np.float32:
        embeddings = embeddings.astype(np.float32)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def save_index(index: faiss.IndexFlatIP, path: str) -> None:
    """Persist a FAISS index to disk.

    Args:
        index: Populated FAISS index.
        path: File path for the saved index (e.g. 'indexes/faiss_index.bin').
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, path)


def load_index(path: str) -> faiss.IndexFlatIP:
    """Load a FAISS index from disk.

    Args:
        path: Path to the saved index file.

    Returns:
        The loaded faiss.IndexFlatIP.

    Raises:
        FileNotFoundError: If the index file does not exist.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"FAISS index not found at: {path}")
    return faiss.read_index(path)


def query_index(
    index: faiss.IndexFlatIP,
    query_vector: np.ndarray,
    k: int = 5,
) -> tuple[list[int], list[float]]:
    """Retrieve the top-k most similar documents for a query vector.

    Args:
        index: Loaded FAISS index (vectors must be normalised).
        query_vector: A (384,) float32 query embedding (normalised).
        k: Number of results to return.

    Returns:
        A tuple of (indices, scores) where scores are cosine similarities
        in the range [0, 1] (clamped from [-1, 1] due to normalisation).
    """
    if query_vector.dtype != np.float32:
        query_vector = query_vector.astype(np.float32)

    query_2d = query_vector.reshape(1, -1)
    # Clamp k to index size
    effective_k = min(k, index.ntotal)
    scores, indices = index.search(query_2d, effective_k)

    raw_scores = scores[0].tolist()
    raw_indices = indices[0].tolist()

    # Cosine similarity from normalised inner product is in [-1,1]; clamp to [0,1]
    clipped = [max(0.0, min(1.0, float(s))) for s in raw_scores]
    return raw_indices, clipped
