"""Tests for src/hybrid_retriever.py — focusing on fuse_scores edge cases."""

from __future__ import annotations

import pytest

from src.hybrid_retriever import fuse_scores, retrieve


# ─── fuse_scores unit tests ──────────────────────────────────────────────────

def test_fuse_scores_basic():
    """Basic fusion of overlapping results should return normalised scores."""
    faiss = ([0, 1, 2], [0.9, 0.7, 0.5])
    tfidf = ([1, 2, 3], [0.8, 0.6, 0.4])
    fused = fuse_scores(faiss, tfidf)
    assert len(fused) > 0
    for idx, score in fused:
        assert 0.0 <= score <= 1.0, f"Score {score} out of range"


def test_fuse_scores_no_overlap():
    """Disjoint result sets should return all indices with no score > 1."""
    faiss = ([0, 1], [0.9, 0.7])
    tfidf = ([2, 3], [0.8, 0.6])
    fused = fuse_scores(faiss, tfidf)
    assert len(fused) == 4
    for _, score in fused:
        assert score <= 1.0


def test_fuse_scores_empty_faiss():
    """Empty FAISS results should still return TF-IDF results."""
    faiss = ([], [])
    tfidf = ([0, 1, 2], [0.8, 0.6, 0.4])
    fused = fuse_scores(faiss, tfidf)
    assert len(fused) == 3


def test_fuse_scores_empty_tfidf():
    """Empty TF-IDF results should still return FAISS results."""
    faiss = ([0, 1, 2], [0.9, 0.7, 0.5])
    tfidf = ([], [])
    fused = fuse_scores(faiss, tfidf)
    assert len(fused) == 3


def test_fuse_scores_both_empty():
    """Both empty inputs should return an empty list."""
    fused = fuse_scores(([], []), ([], []))
    assert fused == []


def test_fuse_scores_single_result():
    """Single result from each retriever should still produce a valid fused list."""
    faiss = ([5], [0.95])
    tfidf = ([5], [0.88])
    fused = fuse_scores(faiss, tfidf)
    assert len(fused) == 1
    assert fused[0][0] == 5
    assert fused[0][1] == 1.0  # only one entry, normalised to 1.0


def test_fuse_scores_tie():
    """Identical scores for different indices should all be kept."""
    faiss = ([0, 1, 2], [0.5, 0.5, 0.5])
    tfidf = ([0, 1, 2], [0.5, 0.5, 0.5])
    fused = fuse_scores(faiss, tfidf)
    assert len(fused) == 3


def test_fuse_scores_sorted_descending():
    """Fused results must be sorted in descending order of score."""
    faiss = ([0, 1, 2, 3], [0.9, 0.5, 0.3, 0.1])
    tfidf = ([0, 2, 3, 4], [0.8, 0.7, 0.2, 0.6])
    fused = fuse_scores(faiss, tfidf)
    scores = [s for _, s in fused]
    assert scores == sorted(scores, reverse=True)


def test_fuse_scores_custom_weights():
    """Custom weights should change the relative contribution of each retriever."""
    faiss = ([0], [1.0])
    tfidf = ([1], [1.0])
    fused_default = dict(fuse_scores(faiss, tfidf))
    fused_custom = dict(fuse_scores(faiss, tfidf, faiss_weight=0.9, tfidf_weight=0.1))
    # With 90/10 split, index 0 (FAISS only) should outscore index 1 (TF-IDF only)
    assert fused_custom[0] > fused_custom[1]


# ─── Integration test ────────────────────────────────────────────────────────

def test_retrieve_result_structure():
    """Full retrieve() must return dicts with all required keys."""
    results = retrieve("I cannot access my account", k=3)
    assert len(results) > 0
    required = {"complaint_text", "category", "sub_category", "resolution", "priority",
                "similarity_score", "retrieval_source"}
    for r in results:
        missing = required - set(r.keys())
        assert not missing, f"Missing keys: {missing}"


def test_retrieve_scores_bounded():
    """All scores returned by retrieve() must be in [0, 1]."""
    results = retrieve("refund for damaged product", k=5)
    for r in results:
        s = r["similarity_score"]
        assert 0.0 <= s <= 1.0, f"Score {s} out of range"


def test_retrieve_sources_valid():
    """retrieval_source must be one of FAISS, TF-IDF, or Hybrid."""
    results = retrieve("billing problem double charged", k=5)
    valid = {"FAISS", "TF-IDF", "Hybrid"}
    for r in results:
        assert r["retrieval_source"] in valid, f"Unknown source: {r['retrieval_source']}"
