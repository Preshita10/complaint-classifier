"""Tests for src/faiss_retriever.py."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.faiss_retriever import build_index, load_index, query_index, save_index
from src.preprocessor import get_embedding


def test_build_index_shape(complaints_df):
    """Index ntotal should equal the number of rows in the dataset."""
    assert complaints_df is not None
    # Just verify the loaded index matches dataset size
    from src.faiss_retriever import load_index
    index = load_index("indexes/faiss_index.bin")
    assert index.ntotal == len(complaints_df)


def test_index_dimension(faiss_index):
    """Loaded index must have 384-dimensional vectors (all-MiniLM-L6-v2)."""
    assert faiss_index.d == 384


def test_save_and_load_index():
    """Index saved to disk must reload with identical ntotal and dim."""
    embeddings = np.random.rand(10, 384).astype(np.float32)
    # Normalise
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / norms

    index = build_index(embeddings)
    assert index.ntotal == 10

    with tempfile.TemporaryDirectory() as tmpdir:
        path = str(Path(tmpdir) / "test_index.bin")
        save_index(index, path)
        loaded = load_index(path)

    assert loaded.ntotal == 10
    assert loaded.d == 384


def test_query_returns_k_results(faiss_index):
    """query_index must return exactly k indices and k scores."""
    vec = get_embedding("I was overcharged on my bill")
    indices, scores = query_index(faiss_index, vec, k=5)
    assert len(indices) == 5
    assert len(scores) == 5


def test_query_scores_in_range(faiss_index):
    """All FAISS cosine similarity scores must be in [0, 1]."""
    vec = get_embedding("service outage cannot login")
    _, scores = query_index(faiss_index, vec, k=5)
    for s in scores:
        assert 0.0 <= s <= 1.0, f"Score out of range: {s}"


def test_query_k_larger_than_index():
    """Querying k > ntotal should return ntotal results without error."""
    embeddings = np.random.rand(3, 384).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings /= norms
    index = build_index(embeddings)
    vec = get_embedding("test query")
    indices, scores = query_index(index, vec, k=10)
    assert len(indices) == 3  # clamped to ntotal


def test_load_missing_index_raises():
    """Loading a non-existent index file should raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_index("/nonexistent/path/index.bin")
