"""End-to-end integration tests for the full complaint classification pipeline."""

from __future__ import annotations

import pytest

from src.hybrid_retriever import retrieve
from src.llm_classifier import classify, validate_output, REQUIRED_KEYS, VALID_PRIORITIES
from src.prompt_builder import build_classification_prompt

SAMPLE_COMPLAINTS = [
    ("billing", "I have been overcharged on my last three invoices and need an immediate refund."),
    ("technical", "The mobile application crashes every single time I try to open it on my Android device."),
    ("delivery", "My package was supposed to arrive 10 days ago and the tracking still shows it in transit."),
    ("defect", "The product I received has a broken screen and several missing components."),
    ("account", "I have been locked out of my account for 5 days and cannot reset my password."),
]


@pytest.fixture(scope="module")
def pipeline_results():
    """Run the full pipeline on all sample complaints once per module."""
    outputs = {}
    for key, complaint in SAMPLE_COMPLAINTS:
        retrieved = retrieve(complaint, k=3)
        prompt = build_classification_prompt(complaint, retrieved)
        result = classify(prompt, query=complaint)
        outputs[key] = {
            "complaint": complaint,
            "retrieved": retrieved,
            "result": result,
        }
    return outputs


def test_pipeline_retrieval_not_empty(pipeline_results):
    """Every complaint must return at least one retrieved document."""
    for key, data in pipeline_results.items():
        assert len(data["retrieved"]) > 0, f"No retrieval results for: {key}"


def test_pipeline_retrieval_scores_valid(pipeline_results):
    """All retrieval scores must be in [0, 1]."""
    for key, data in pipeline_results.items():
        for r in data["retrieved"]:
            s = r["similarity_score"]
            assert 0.0 <= s <= 1.0, f"[{key}] score {s} out of range"


def test_pipeline_classification_dict(pipeline_results):
    """Classification output must be a dict for all sample inputs."""
    for key, data in pipeline_results.items():
        assert isinstance(data["result"], dict), f"[{key}] result is not a dict"


def test_pipeline_all_required_keys(pipeline_results):
    """Classification output must contain all required keys."""
    for key, data in pipeline_results.items():
        missing = REQUIRED_KEYS - set(data["result"].keys())
        assert not missing, f"[{key}] missing keys: {missing}"


def test_pipeline_valid_priority(pipeline_results):
    """Priority must be one of Low, Medium, High."""
    for key, data in pipeline_results.items():
        p = data["result"].get("priority")
        assert p in VALID_PRIORITIES, f"[{key}] invalid priority: {p}"


def test_pipeline_confidence_in_range(pipeline_results):
    """Confidence must be a float in [0, 1]."""
    for key, data in pipeline_results.items():
        conf = float(data["result"].get("confidence", -1))
        assert 0.0 <= conf <= 1.0, f"[{key}] confidence {conf} out of range"


def test_pipeline_validate_output(pipeline_results):
    """validate_output() must return True for all pipeline results."""
    for key, data in pipeline_results.items():
        assert validate_output(data["result"]), f"[{key}] failed validation: {data['result']}"


def test_pipeline_billing_category(pipeline_results):
    """Billing complaint should be classified as Billing Issue."""
    result = pipeline_results["billing"]["result"]
    assert result["category"] == "Billing Issue", (
        f"Expected 'Billing Issue', got '{result['category']}'"
    )


def test_pipeline_account_category(pipeline_results):
    """Account lockout complaint should be classified as Account Access."""
    result = pipeline_results["account"]["result"]
    assert result["category"] == "Account Access", (
        f"Expected 'Account Access', got '{result['category']}'"
    )
