"""Tests for src/llm_classifier.py — JSON parsing, validation, and fallback."""

from __future__ import annotations

import pytest

from src.llm_classifier import (
    REQUIRED_KEYS,
    VALID_PRIORITIES,
    _extract_json,
    _rule_based_fallback,
    classify,
    validate_output,
)
from src.hybrid_retriever import retrieve
from src.prompt_builder import build_classification_prompt


# ─── _extract_json ────────────────────────────────────────────────────────────

def test_extract_json_plain():
    """Plain JSON string should be parsed without error."""
    text = '{"category": "Billing Issue", "priority": "High"}'
    result = _extract_json(text)
    assert result["category"] == "Billing Issue"


def test_extract_json_with_markdown_fences():
    """JSON wrapped in markdown code fences should be extracted correctly."""
    text = '```json\n{"category": "Technical Support", "priority": "Medium"}\n```'
    result = _extract_json(text)
    assert result["priority"] == "Medium"


def test_extract_json_with_surrounding_text():
    """JSON embedded in prose should be extracted via regex."""
    text = 'Here is the result: {"category": "Account Access", "priority": "High"} done.'
    result = _extract_json(text)
    assert result["category"] == "Account Access"


def test_extract_json_invalid_raises():
    """Completely invalid text should raise ValueError."""
    with pytest.raises(ValueError):
        _extract_json("this is not json at all {broken")


# ─── validate_output ──────────────────────────────────────────────────────────

def _valid_output():
    return {
        "category": "Billing Issue",
        "sub_category": "Overcharge",
        "priority": "High",
        "confidence": 0.92,
        "reasoning": "The customer was charged twice.",
        "suggested_resolution": "Issue a refund.",
        "escalate": True,
    }


def test_validate_output_valid():
    assert validate_output(_valid_output()) is True


def test_validate_output_missing_key():
    out = _valid_output()
    del out["confidence"]
    assert validate_output(out) is False


def test_validate_output_invalid_priority():
    out = _valid_output()
    out["priority"] = "Critical"
    assert validate_output(out) is False


def test_validate_output_confidence_out_of_range():
    out = _valid_output()
    out["confidence"] = 1.5
    assert validate_output(out) is False


def test_validate_output_escalate_string_coercion():
    """String 'true'/'false' for escalate should be coerced to bool."""
    out = _valid_output()
    out["escalate"] = "true"
    assert validate_output(out) is True
    assert out["escalate"] is True


def test_validate_output_not_dict():
    assert validate_output("not a dict") is False  # type: ignore


# ─── _rule_based_fallback ────────────────────────────────────────────────────

@pytest.mark.parametrize("query,expected_cat", [
    ("I was charged twice on my invoice", "Billing Issue"),
    ("The app keeps crashing on startup", "Technical Support"),
    ("My package has not been delivered", "Delivery Problem"),
    ("The product arrived damaged", "Product Defect"),
    ("I want a full refund for this service", "Refund Request"),
    ("I cannot log into my account", "Account Access"),
    ("The entire service is down", "Service Outage"),
    ("What are your business hours", "General Inquiry"),
])
def test_rule_based_fallback_categories(query, expected_cat):
    result = _rule_based_fallback(query)
    assert result["category"] == expected_cat


def test_rule_based_fallback_has_all_keys():
    result = _rule_based_fallback("test complaint")
    assert REQUIRED_KEYS.issubset(set(result.keys()))


def test_rule_based_fallback_confidence_range():
    result = _rule_based_fallback("random complaint text")
    assert 0.0 <= float(result["confidence"]) <= 1.0


# ─── classify (integration) ──────────────────────────────────────────────────

def test_classify_returns_dict():
    """classify() must return a dict for a billing complaint."""
    query = "I was billed incorrectly this month."
    retrieved = retrieve(query, k=3)
    prompt = build_classification_prompt(query, retrieved)
    result = classify(prompt, query=query)
    assert isinstance(result, dict)


def test_classify_all_required_keys():
    """classify() output must contain all required keys."""
    query = "My delivery is 2 weeks late."
    retrieved = retrieve(query, k=3)
    prompt = build_classification_prompt(query, retrieved)
    result = classify(prompt, query=query)
    assert REQUIRED_KEYS.issubset(set(result.keys()))


def test_classify_valid_priority():
    """classify() must return a valid priority value."""
    query = "The website is completely inaccessible."
    retrieved = retrieve(query, k=3)
    prompt = build_classification_prompt(query, retrieved)
    result = classify(prompt, query=query)
    assert result["priority"] in VALID_PRIORITIES
