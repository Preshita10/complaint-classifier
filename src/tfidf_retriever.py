"""TF-IDF based sparse retrieval for the complaint classifier."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def build_tfidf(
    texts: list[str],
) -> tuple[TfidfVectorizer, Any]:
    """Fit a TF-IDF vectorizer on a corpus of complaint texts.

    Args:
        texts: List of pre-cleaned complaint strings.

    Returns:
        A tuple of (fitted TfidfVectorizer, sparse document-term matrix).
    """
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=10_000,
        sublinear_tf=True,
        strip_accents="unicode",
        analyzer="word",
        token_pattern=r"\w{2,}",
    )
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


def save_tfidf(
    vectorizer: TfidfVectorizer,
    matrix: Any,
    base_path: str,
) -> None:
    """Save the TF-IDF vectorizer and document matrix to disk.

    Args:
        vectorizer: Fitted TfidfVectorizer instance.
        matrix: Sparse document-term matrix.
        base_path: Base path prefix; saves '<base_path>_vectorizer.pkl'
                   and '<base_path>_matrix.pkl'.
    """
    Path(base_path).parent.mkdir(parents=True, exist_ok=True)
    with open(f"{base_path}_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    with open(f"{base_path}_matrix.pkl", "wb") as f:
        pickle.dump(matrix, f)


def load_tfidf(base_path: str) -> tuple[TfidfVectorizer, Any]:
    """Load a saved TF-IDF vectorizer and matrix from disk.

    Args:
        base_path: Base path prefix used when saving (without _vectorizer.pkl suffix).

    Returns:
        A tuple of (TfidfVectorizer, sparse matrix).

    Raises:
        FileNotFoundError: If either pickle file does not exist.
    """
    vec_path = f"{base_path}_vectorizer.pkl"
    mat_path = f"{base_path}_matrix.pkl"

    for p in (vec_path, mat_path):
        if not Path(p).exists():
            raise FileNotFoundError(f"TF-IDF artifact not found: {p}")

    with open(vec_path, "rb") as f:
        vectorizer: TfidfVectorizer = pickle.load(f)
    with open(mat_path, "rb") as f:
        matrix = pickle.load(f)

    return vectorizer, matrix


def query_tfidf(
    vectorizer: TfidfVectorizer,
    matrix: Any,
    query: str,
    k: int = 5,
) -> tuple[list[int], list[float]]:
    """Retrieve the top-k most similar documents using TF-IDF cosine similarity.

    Args:
        vectorizer: Fitted TfidfVectorizer.
        matrix: Sparse document-term matrix (N x vocab).
        query: Raw query string (will be transformed by the vectorizer).
        k: Number of results to return.

    Returns:
        A tuple of (indices, scores) with scores in [0, 1].
    """
    query_vec = vectorizer.transform([query])
    sims = cosine_similarity(query_vec, matrix).flatten()

    effective_k = min(k, len(sims))
    top_indices = np.argsort(sims)[::-1][:effective_k].tolist()
    top_scores = [float(sims[i]) for i in top_indices]
    return top_indices, top_scores
