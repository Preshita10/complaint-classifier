"""Shared utility functions for the complaint classifier pipeline."""

from __future__ import annotations

import pandas as pd


REQUIRED_COLUMNS = {"complaint_text", "category", "sub_category", "resolution", "priority"}
VALID_PRIORITIES = {"Low", "Medium", "High"}


def load_dataset(path: str) -> pd.DataFrame:
    """Load and validate the complaints CSV.

    Args:
        path: Absolute or relative path to the CSV file.

    Returns:
        Validated DataFrame with required columns present.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If required columns are missing.
    """
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset not found at: {path}")

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df.dropna(subset=["complaint_text"])
    df = df.reset_index(drop=True)
    return df


def normalize_scores(scores: list[float]) -> list[float]:
    """Min-max normalize a list of floats to the [0, 1] range.

    Args:
        scores: List of raw similarity or relevance scores.

    Returns:
        Normalized list of floats. Returns original if all values are equal.
    """
    if not scores:
        return []
    min_s = min(scores)
    max_s = max(scores)
    if max_s == min_s:
        return [1.0] * len(scores)
    return [(s - min_s) / (max_s - min_s) for s in scores]


def get_priority_color(priority: str) -> str:
    """Return a hex color code for the given priority level.

    Args:
        priority: One of 'High', 'Medium', or 'Low'.

    Returns:
        Hex color string.
    """
    return {
        "High": "#FF4444",
        "Medium": "#FFA500",
        "Low": "#44BB44",
    }.get(priority, "#888888")


def format_confidence(conf: float) -> str:
    """Format a confidence float as a human-readable percentage string with emoji.

    Args:
        conf: Confidence value between 0.0 and 1.0.

    Returns:
        Formatted string such as '87% ✅'.
    """
    pct = int(round(conf * 100))
    if conf >= 0.85:
        emoji = "✅"
    elif conf >= 0.65:
        emoji = "⚠️"
    else:
        emoji = "❌"
    return f"{pct}% {emoji}"
