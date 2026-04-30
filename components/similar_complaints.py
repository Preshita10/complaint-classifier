"""Similar complaints component — light theme."""

from __future__ import annotations

import streamlit as st

PRIORITY_COLORS = {"High": "#DC2626", "Medium": "#D97706", "Low": "#16A34A"}


def render_similar_complaints(retrieved: list[dict]) -> None:
    """Render retrieved complaints with similarity scores."""
    st.markdown(
        '<p style="font-size:0.78rem; font-weight:600; color:#64748B; '
        'text-transform:uppercase; letter-spacing:0.6px; margin-bottom:12px;">'
        '🔍 Similar Past Complaints</p>',
        unsafe_allow_html=True,
    )

    if not retrieved:
        st.info("No similar complaints found.")
        return

    for item in retrieved:
        score    = item.get("similarity_score", 0.0)
        text     = item.get("complaint_text", "")
        category = item.get("category", "")
        priority = item.get("priority", "Low")

        truncated = text[:95] + "…" if len(text) > 95 else text
        pri_color = PRIORITY_COLORS.get(priority, "#64748B")
        score_pct = int(score * 100)
        bar_width = max(4, score_pct)

        st.markdown(
            f"""
            <div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;padding:12px 14px;margin-bottom:10px;box-shadow:0 1px 4px rgba(0,0,0,0.04);">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:7px;">
                    <span style="background:#F1F5F9;color:#334155;padding:2px 9px;border-radius:5px;font-size:0.75rem;font-weight:600;">{category}</span>
                    <span style="background:{pri_color}15;color:{pri_color};padding:2px 8px;border-radius:5px;font-size:0.72rem;font-weight:600;">{priority}</span>
                </div>
                <p style="color:#475569;font-size:0.84rem;margin:0 0 8px 0;line-height:1.5;">{truncated}</p>
                <div style="display:flex;align-items:center;gap:8px;">
                    <div style="flex:1;background:#F1F5F9;border-radius:4px;height:5px;">
                        <div style="width:{bar_width}%;background:#1E3A5F;border-radius:4px;height:5px;"></div>
                    </div>
                    <span style="font-size:0.75rem;color:#64748B;font-weight:600;white-space:nowrap;">{score_pct}% match</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
