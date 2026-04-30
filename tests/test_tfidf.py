"""Tests for src/tfidf_retriever.py."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from src.tfidf_retriever import build_tfidf, load_tfidf, query_tfidf, save_tfidf
from src.preprocessor import clean_text


def test_build_tfidf_shape(complaints_df):
    """TF-IDF matrix rows must equal number of documents."""
    texts = [clean_text(t) for t in complaints_df["complaint_text"].tolist()]
    vectorizer, matrix = build_tfidf(texts)
    assert matrix.shape[0] == len(texts)


def test_build_tfidf_max_features(complaints_df):
    """TF-IDF vocabulary must not exceed max_features=10000."""
    texts = [clean_text(t) for t in complaints_df["complaint_text"].tolist()]
    vectorizer, _ = build_tfidf(texts)
    assert len(vectorizer.vocabulary_) <= 10_000


def test_save_and_load_tfidf(complaints_df):
    """Save + reload TF-IDF should produce same vocabulary."""
    texts = [clean_text(t) for t in complaints_df["complaint_text"][:50].tolist()]
    vectorizer, matrix = build_tfidf(texts)

    with tempfile.TemporaryDirectory() as tmpdir:
        base = str(Path(tmpdir) / "tfidf")
        save_tfidf(vectorizer, matrix, base)
        loaded_vec, loaded_mat = load_tfidf(base)

    assert set(loaded_vec.vocabulary_.keys()) == set(vectorizer.vocabulary_.keys())
    assert loaded_mat.shape == matrix.shape


def test_query_returns_k_results(tfidf_artifacts):
    """query_tfidf must return exactly k indices and k scores."""
    vectorizer, matrix = tfidf_artifacts
    indices, scores = query_tfidf(vectorizer, matrix, "wrong charge invoice billing", k=5)
    assert len(indices) == 5
    assert len(scores) == 5


def test_query_scores_in_range(tfidf_artifacts):
    """TF-IDF cosine similarity scores must be in [0, 1]."""
    vectorizer, matrix = tfidf_artifacts
    _, scores = query_tfidf(vectorizer, matrix, "password reset not working", k=5)
    for s in scores:
        assert 0.0 <= s <= 1.0, f"Score out of range: {s}"


def test_query_empty_string(tfidf_artifacts):
    """An empty query should return results without raising an error."""
    vectorizer, matrix = tfidf_artifacts
    indices, scores = query_tfidf(vectorizer, matrix, "", k=3)
    assert len(indices) == 3


def test_load_missing_tfidf_raises():
    """Loading a non-existent TF-IDF artifact should raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_tfidf("/nonexistent/path/tfidf")
