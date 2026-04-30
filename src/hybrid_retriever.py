"""Hybrid retrieval combining FAISS dense search and TF-IDF sparse search."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.faiss_retriever import load_index, query_index
from src.preprocessor import get_embedding
from src.tfidf_retriever import load_tfidf, query_tfidf
from src.utils import normalize_scores

# Default index paths — resolved relative to the project root
_FAISS_PATH = "indexes/faiss_index.bin"
_TFIDF_BASE = "indexes/tfidf"
_LOOKUP_PATH = "indexes/complaints_indexed.pkl"


def fuse_scores(
    faiss_results: tuple[list[int], list[float]],
    tfidf_results: tuple[list[int], list[float]],
    faiss_weight: float = 0.6,
    tfidf_weight: float = 0.4,
) -> list[tuple[int, float]]:
    """Fuse FAISS and TF-IDF results using weighted reciprocal-rank-style fusion.

    Both score lists are independently min-max normalised to [0,1], then
    combined via a weighted sum. Duplicates are resolved by taking the maximum
    fused score.

    Args:
        faiss_results: (indices, scores) from FAISS retrieval.
        tfidf_results: (indices, scores) from TF-IDF retrieval.
        faiss_weight: Weight for FAISS scores (default 0.6).
        tfidf_weight: Weight for TF-IDF scores (default 0.4).

    Returns:
        Sorted list of (index, fused_score) tuples, descending by score.
    """
    faiss_idx, faiss_scores = faiss_results
    tfidf_idx, tfidf_scores = tfidf_results

    norm_faiss = normalize_scores(faiss_scores)
    norm_tfidf = normalize_scores(tfidf_scores)

    score_map: dict[int, float] = {}

    for idx, score in zip(faiss_idx, norm_faiss):
        score_map[idx] = score_map.get(idx, 0.0) + faiss_weight * score

    for idx, score in zip(tfidf_idx, norm_tfidf):
        score_map[idx] = score_map.get(idx, 0.0) + tfidf_weight * score

    # Normalise fused scores so maximum is 1.0
    if score_map:
        max_score = max(score_map.values())
        if max_score > 0:
            score_map = {k: v / max_score for k, v in score_map.items()}

    fused = sorted(score_map.items(), key=lambda x: x[1], reverse=True)
    return fused


def retrieve(
    query: str,
    k: int = 5,
    faiss_weight: float = 0.6,
    tfidf_weight: float = 0.4,
    faiss_path: str = _FAISS_PATH,
    tfidf_base: str = _TFIDF_BASE,
    lookup_path: str = _LOOKUP_PATH,
) -> list[dict]:
    """Run the full hybrid retrieval pipeline for a query string.

    Args:
        query: Raw complaint text from the user.
        k: Number of results to return.
        faiss_weight: Weight for FAISS scores.
        tfidf_weight: Weight for TF-IDF scores.
        faiss_path: Path to the FAISS index file.
        tfidf_base: Base path for TF-IDF artifacts.
        lookup_path: Path to the complaints lookup table pickle.

    Returns:
        List of dicts, each containing:
            complaint_text, category, sub_category, resolution,
            priority, similarity_score, retrieval_source
    """
    # Load indexes
    faiss_index = load_index(faiss_path)
    vectorizer, tfidf_matrix = load_tfidf(tfidf_base)

    with open(lookup_path, "rb") as f:
        lookup_df: pd.DataFrame = pickle.load(f)

    # Query both retrievers
    query_vec = get_embedding(query)
    faiss_results = query_index(faiss_index, query_vec, k=k * 2)
    tfidf_results = query_tfidf(vectorizer, tfidf_matrix, query, k=k * 2)

    # Track which source each index came from
    faiss_set = set(faiss_results[0])
    tfidf_set = set(tfidf_results[0])

    fused = fuse_scores(faiss_results, tfidf_results, faiss_weight, tfidf_weight)
    top_k = fused[:k]

    results = []
    for idx, score in top_k:
        if idx < 0 or idx >= len(lookup_df):
            continue
        row = lookup_df.iloc[idx]

        if idx in faiss_set and idx in tfidf_set:
            source = "Hybrid"
        elif idx in faiss_set:
            source = "FAISS"
        else:
            source = "TF-IDF"

        results.append(
            {
                "complaint_text": str(row["complaint_text"]),
                "category": str(row["category"]),
                "sub_category": str(row["sub_category"]),
                "resolution": str(row["resolution"]),
                "priority": str(row["priority"]),
                "similarity_score": round(score, 4),
                "retrieval_source": source,
            }
        )

    return results
