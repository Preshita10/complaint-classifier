"""LLM-based classification with fallback and output validation."""

from __future__ import annotations

import json
import os
import re

from dotenv import load_dotenv
from groq import Groq

from src.prompt_builder import build_strict_prompt

load_dotenv()

REQUIRED_KEYS = {
    "categories",
    "sub_categories",
    "primary_category",
    "priority",
    "confidence",
    "reasoning",
    "suggested_resolution",
    "escalate",
}

VALID_PRIORITIES = {"Low", "Medium", "High"}
VALID_CATEGORIES = {
    "Billing Issue",
    "Technical Support",
    "Delivery Problem",
    "Product Defect",
    "Refund Request",
    "Account Access",
    "Service Outage",
    "General Inquiry",
}

DEPARTMENT_MAP = {
    "Billing Issue":      "Billing Team",
    "Technical Support":  "Tech Support Team",
    "Delivery Problem":   "Logistics Team",
    "Product Defect":     "Product Quality Team",
    "Refund Request":     "Refunds & Returns Team",
    "Account Access":     "Account Management Team",
    "Service Outage":     "Infrastructure Team",
    "General Inquiry":    "Customer Service Team",
}

_client: Groq | None = None


def _get_client() -> Groq:
    """Lazily initialise the Groq client (singleton)."""
    global _client
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY is not set in the environment.")
        _client = Groq(api_key=api_key)
    return _client


def _extract_json(text: str) -> dict:
    """Extract and parse JSON from LLM response text."""
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    cleaned = cleaned.rstrip("`").strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not extract valid JSON from response: {text[:200]}")


def _derive_departments(categories: list[str]) -> list[str]:
    """Map classified categories to their routing departments."""
    return [DEPARTMENT_MAP.get(cat, "Customer Service Team") for cat in categories]


def classify(prompt: str, query: str = "", temperature: float = 0.3) -> dict:
    """Classify a complaint using the Groq LLM API.

    Supports multi-label classification — complaints spanning multiple issues
    will return all relevant categories and departments.

    Args:
        prompt: Full classification prompt from prompt_builder.
        query: Original raw complaint text (used for fallback/retry).
        temperature: LLM sampling temperature (default 0.3 for consistency).

    Returns:
        Validated classification dictionary with all required keys plus
        a 'departments' list derived from classified categories.
    """
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    try:
        client = _get_client()

        # First attempt
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=600,
        )
        raw = response.choices[0].message.content or ""

        try:
            result = _extract_json(raw)
            if validate_output(result):
                result["departments"] = _derive_departments(result["categories"])
                return result
        except (ValueError, KeyError):
            pass

        # Retry with strict prompt
        if query:
            strict_prompt = build_strict_prompt(query)
            retry_response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": strict_prompt}],
                temperature=0.0,
                max_tokens=600,
            )
            retry_raw = retry_response.choices[0].message.content or ""
            try:
                result = _extract_json(retry_raw)
                if validate_output(result):
                    result["departments"] = _derive_departments(result["categories"])
                    return result
            except (ValueError, KeyError):
                pass

    except Exception:
        pass

    return _rule_based_fallback(query)


def validate_output(output: dict) -> bool:
    """Validate that the LLM output contains all required keys with correct types."""
    if not isinstance(output, dict):
        return False

    if not REQUIRED_KEYS.issubset(output.keys()):
        return False

    # Validate categories list
    cats = output.get("categories")
    if not isinstance(cats, list) or len(cats) == 0:
        return False
    # Filter to only valid categories, remove unknowns
    valid_cats = [c for c in cats if c in VALID_CATEGORIES]
    if not valid_cats:
        return False
    output["categories"] = valid_cats

    # Ensure sub_categories matches length
    subs = output.get("sub_categories", [])
    if not isinstance(subs, list):
        subs = []
    # Pad or trim sub_categories to match categories length
    while len(subs) < len(valid_cats):
        subs.append("General")
    output["sub_categories"] = subs[:len(valid_cats)]

    # Validate primary_category
    if output.get("primary_category") not in VALID_CATEGORIES:
        output["primary_category"] = valid_cats[0]

    if output.get("priority") not in VALID_PRIORITIES:
        return False

    try:
        conf = float(output["confidence"])
        if not (0.0 <= conf <= 1.0):
            return False
    except (TypeError, ValueError):
        return False

    if not isinstance(output.get("escalate"), bool):
        val = str(output.get("escalate", "")).lower()
        if val in ("true", "false"):
            output["escalate"] = val == "true"
        else:
            return False

    output["confidence"] = float(output["confidence"])
    return True


def _rule_based_fallback(query: str) -> dict:
    """Keyword-based fallback classifier supporting multiple categories."""
    text = query.lower()

    categories = []
    sub_categories = []

    if any(w in text for w in ["bill", "charge", "invoice", "payment", "overcharg", "fee"]):
        categories.append("Billing Issue")
        sub_categories.append("Overcharge")

    if any(w in text for w in ["crash", "error", "bug", "broken app", "not working", "slow", "glitch"]):
        categories.append("Technical Support")
        sub_categories.append("App Crash")

    if any(w in text for w in ["deliver", "package", "shipment", "tracking", "arrived", "shipping"]):
        categories.append("Delivery Problem")
        sub_categories.append("Late Delivery")

    if any(w in text for w in ["defect", "broken", "damage", "cracked", "wrong item", "faulty"]):
        categories.append("Product Defect")
        sub_categories.append("Physical Damage")

    if any(w in text for w in ["refund", "money back", "reimburse"]):
        categories.append("Refund Request")
        sub_categories.append("Service Not Received")

    if any(w in text for w in ["login", "password", "account", "locked", "access"]):
        categories.append("Account Access")
        sub_categories.append("Account Locked")

    if any(w in text for w in ["down", "outage", "unavailable", "offline", "not accessible"]):
        categories.append("Service Outage")
        sub_categories.append("Complete Outage")

    if not categories:
        categories = ["General Inquiry"]
        sub_categories = ["Product Information"]

    priority = "High" if len(categories) > 1 else "Low"
    primary = categories[0]

    return {
        "categories": categories,
        "sub_categories": sub_categories,
        "primary_category": primary,
        "departments": _derive_departments(categories),
        "priority": priority,
        "confidence": 0.50,
        "reasoning": "Classified using keyword-based fallback due to LLM unavailability.",
        "suggested_resolution": "Route to the appropriate support teams for manual review.",
        "escalate": priority == "High",
    }
