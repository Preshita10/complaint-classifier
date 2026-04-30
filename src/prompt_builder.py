"""Prompt construction utilities for the LLM classification step."""

from __future__ import annotations

CATEGORIES = [
    "Billing Issue",
    "Technical Support",
    "Delivery Problem",
    "Product Defect",
    "Refund Request",
    "Account Access",
    "Service Outage",
    "General Inquiry",
]

PRIORITIES = ["Low", "Medium", "High"]

JSON_SCHEMA = """{
  "categories": ["<category1>", "<category2 if applicable>"],
  "sub_categories": ["<sub-cat for category1>", "<sub-cat for category2 if applicable>"],
  "primary_category": "<the single most relevant category>",
  "priority": "<Low | Medium | High>",
  "confidence": <float between 0.0 and 1.0>,
  "reasoning": "<2-3 sentences explaining ALL classifications>",
  "suggested_resolution": "<actionable steps covering all identified issues>",
  "escalate": <true | false>
}"""


def build_classification_prompt(
    query: str,
    retrieved_complaints: list[dict],
) -> str:
    """Build a structured few-shot classification prompt.

    Uses the retrieved similar complaints as in-context examples to guide
    the LLM toward accurate, consistent classification.

    Args:
        query: The raw customer complaint text to classify.
        retrieved_complaints: List of dicts from the hybrid retriever, each
            containing keys: complaint_text, category, sub_category,
            resolution, priority, similarity_score.

    Returns:
        A complete prompt string ready to send to the LLM.
    """
    categories_str = "\n".join(f"  - {c}" for c in CATEGORIES)

    examples_block = ""
    for i, ex in enumerate(retrieved_complaints[:5], start=1):
        score_pct = int(ex.get("similarity_score", 0) * 100)
        examples_block += (
            f"\nExample {i} (similarity: {score_pct}%):\n"
            f"  Complaint : {ex['complaint_text']}\n"
            f"  Category  : {ex['category']}\n"
            f"  Sub-cat   : {ex['sub_category']}\n"
            f"  Priority  : {ex['priority']}\n"
            f"  Resolution: {ex['resolution']}\n"
        )

    prompt = f"""You are an expert customer support classifier.
Your task is to classify a customer complaint into one or more categories and determine routing.

VALID CATEGORIES (choose ALL that apply):
{categories_str}

PRIORITY RULES — follow these exactly:
  HIGH   → Direct financial loss (duplicate charge, unauthorized charge, missing refund over $20),
            account locked/compromised, complete service outage affecting business operations,
            legal or safety risk, data breach, product causing physical harm.
  MEDIUM → Order delayed beyond expected date, wrong item received, partial refund dispute,
            app bug that blocks a specific feature but app still works, product defect under warranty,
            refund requested but not yet overdue, delivery to wrong address.
  LOW    → General questions, informational requests, cosmetic product issues, minor inconvenience,
            delivery slightly late but still within extended window, feedback or suggestions,
            password reset (self-serviceable), non-urgent account updates.

SIMILAR COMPLAINTS FROM KNOWLEDGE BASE (use as reference):
{examples_block}

COMPLAINT TO CLASSIFY:
\"\"\"{query}\"\"\"

INSTRUCTIONS:
1. Analyse the complaint carefully for ALL distinct issues mentioned.
2. If the complaint spans MULTIPLE issues (e.g. billing problem + broken product), include EVERY relevant category in the "categories" array.
3. "categories" must contain at least 1 and at most 4 valid categories.
4. "sub_categories" must have the same length as "categories", one sub-category per category.
5. "primary_category" is the single most dominant issue.
6. "priority" is the HIGHEST priority across all identified issues, determined strictly by the PRIORITY RULES above.
7. escalate = true ONLY if: priority is High AND involves financial loss, data breach, complete service unavailability, or legal/safety risk. Do NOT escalate Medium or Low priority complaints.
8. Return ONLY valid JSON with no markdown, no code fences, no extra text.
9. The JSON must exactly match this schema:

{JSON_SCHEMA}

Respond with ONLY the JSON object. Nothing else."""

    return prompt


def build_strict_prompt(query: str) -> str:
    """Build a minimal, strict prompt for retry classification attempts.

    Used when the first LLM response cannot be parsed as valid JSON.

    Args:
        query: The raw customer complaint text.

    Returns:
        A simplified prompt string requesting JSON only.
    """
    categories_str = ", ".join(CATEGORIES)

    return f"""Classify this customer complaint. Return ONLY a JSON object.

Complaint: \"{query}\"

Valid categories: {categories_str}

Priority rules:
- High: financial loss, account locked, complete outage, legal/safety risk
- Medium: delayed order, wrong item, app bug, product defect, partial refund dispute
- Low: general questions, minor inconvenience, cosmetic issues, informational requests

If the complaint has multiple issues, include all relevant categories in the array.

Required JSON format (no markdown, no explanation):
{JSON_SCHEMA}"""
