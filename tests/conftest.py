"""Shared pytest fixtures for the ComplaintIQ test suite."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from src.faiss_retriever import load_index
from src.tfidf_retriever import load_tfidf
from src.utils import load_dataset

FAISS_PATH = "indexes/faiss_index.bin"
TFIDF_BASE = "indexes/tfidf"
LOOKUP_PATH = "indexes/complaints_indexed.pkl"
DATA_PATH = "data/complaints.csv"


@pytest.fixture(scope="session")
def complaints_df():
    """Load complaints.csv once per test session."""
    return load_dataset(DATA_PATH)


@pytest.fixture(scope="session")
def faiss_index():
    """Load FAISS index once per test session."""
    return load_index(FAISS_PATH)


@pytest.fixture(scope="session")
def tfidf_artifacts():
    """Load TF-IDF vectorizer and matrix once per test session."""
    return load_tfidf(TFIDF_BASE)


@pytest.fixture(scope="session")
def lookup_df():
    """Load complaint lookup table once per test session."""
    with open(LOOKUP_PATH, "rb") as f:
        return pickle.load(f)
