"""Result card component — light theme, multi-label support."""

from __future__ import annotations

import streamlit as st
from src.utils import format_confidence, get_priority_color


CATEGORY_ICONS = {
    "Billing Issue":      "💳",
    "Technical Support":  "🔧",
    "Delivery Problem":   "📦",
    "Product Defect":     "⚠️",
    "Refund Request":     "💰",
    "Account Access":     "🔐",
    "Service Outage":     "🚨",
    "General Inquiry":    "💬",
}

CATEGORY_COLORS = {
    "Billing Issue":      "#1E3A5F",
    "Technical Support":  "#0891B2",
    "Delivery Problem":   "#F59E0B",
    "Product Defect":     "#EF4444",
    "Refund Request":     "#10B981",
    "Account Access":     "#2D5086",
    "Service Outage":     "#F97316",
    "General Inquiry":    "#64748B",
}

DEPT_COLORS = {
    "Billing Team":           ("#EFF6FF", "#1E3A5F"),
    "Tech Support Team":      ("#ECFEFF", "#0891B2"),
    "Logistics Team":         ("#FFFBEB", "#D97706"),
    "Product Quality Team":   ("#FEF2F2", "#DC2626"),
    "Refunds & Returns Team": ("#F0FDF4", "#16A34A"),
    "Account Management Team":("#EFF6FF", "#2D5086"),
    "Infrastructure Team":    ("#FFF7ED", "#EA580C"),
    "Customer Service Team":  ("#F8FAFC", "#475569"),
}

PRIORITY_BG = {
    "High":   ("rgba(239,68,68,0.1)",   "#DC2626"),
    "Medium": ("rgba(245,158,11,0.1)",  "#D97706"),
    "Low":    ("rgba(34,197,94,0.1)",   "#16A34A"),
}


def render_result_card(result: dict, ticket_id: str = "") -> None:
    """Render the classification result as a light-themed card.

    Supports multi-label results — shows all categories and all departments.
    """
    categories   = result.get("categories", [result.get("category", "Unknown")])
    sub_cats     = result.get("sub_categories", [result.get("sub_category", "")])
    departments  = result.get("departments", [])
    primary      = result.get("primary_category", categories[0] if categories else "Unknown")
    priority     = result.get("priority", "Low")
    confidence   = float(result.get("confidence", 0.0))
    reasoning    = result.get("reasoning", "")
    resolution   = result.get("suggested_resolution", "")
    escalate     = result.get("escalate", False)

    pri_bg, pri_color = PRIORITY_BG.get(priority, ("rgba(100,116,139,0.1)", "#475569"))
    conf_str = format_confidence(confidence)

    # ── Ticket ID banner ─────────────────────────────────────────────────────
    if ticket_id:
        st.markdown(
            f"""
            <div style="
                display:flex; justify-content:space-between; align-items:center;
                background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;
                padding:8px 14px; margin-bottom:12px;
            ">
                <span style="font-size:0.75rem; color:#64748B; font-weight:500;">
                    Ticket Reference
                </span>
                <span style="
                    font-size:0.85rem; font-weight:700; color:#1E3A5F;
                    letter-spacing:0.5px; font-family:monospace;
                ">{ticket_id}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── Categories (multi-label) ──────────────────────────────────────────────
    categories_html = ""
    for i, cat in enumerate(categories):
        icon  = CATEGORY_ICONS.get(cat, "📋")
        color = CATEGORY_COLORS.get(cat, "#64748B")
        sub   = sub_cats[i] if i < len(sub_cats) else ""
        is_primary = (cat == primary)
        border = f"border: 2px solid {color};" if is_primary else f"border: 1px solid {color}40;"
        primary_badge = (
            f'<span style="font-size:0.68rem; font-weight:700; color:{color}; '
            f'background:{color}15; padding:2px 8px; border-radius:4px; '
            f'white-space:nowrap;">PRIMARY</span>'
            if is_primary else ""
        )
        categories_html += f"""
        <div style="
            display:flex; align-items:center; gap:10px;
            background:{color}08; {border}
            border-radius:10px; padding:10px 14px; margin-bottom:8px;
        ">
            <span style="font-size:1.4rem;">{icon}</span>
            <div style="flex:1;">
                <div style="font-size:0.95rem; font-weight:700; color:#1E293B;">{cat}</div>
                <div style="font-size:0.78rem; color:#64748B; margin-top:1px;">{sub}</div>
            </div>
            {primary_badge}
        </div>
        """

    classification_label = "Classification" if len(categories) == 1 else f"{len(categories)} Issues Detected"
    priority_label = priority.upper() + " PRIORITY"

    st.markdown(
        f"""
        <div style="background:#FFFFFF;border:1px solid #E2E8F0;border-left:4px solid {pri_color};border-radius:12px;padding:16px 18px;margin-bottom:12px;box-shadow:0 1px 6px rgba(0,0,0,0.06);">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
                <span style="font-size:0.72rem;font-weight:700;color:#64748B;text-transform:uppercase;letter-spacing:0.8px;">{classification_label}</span>
                <span style="background:{pri_bg};color:{pri_color};border:1px solid {pri_color}40;padding:3px 12px;border-radius:20px;font-size:0.72rem;font-weight:700;letter-spacing:0.6px;">{priority_label}</span>
            </div>
            {categories_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Department routing ────────────────────────────────────────────────────
    if departments:
        dept_tags = ""
        for dept in departments:
            bg, color = DEPT_COLORS.get(dept, ("#F1F5F9", "#475569"))
            dept_tags += f"""
            <span style="
                background:{bg}; color:{color};
                border:1px solid {color}30;
                padding:4px 12px; border-radius:20px;
                font-size:0.78rem; font-weight:600;
                display:inline-flex; align-items:center; gap:5px;
            ">→ {dept}</span>
            """

        dept_label = "Routing to Departments" if len(departments) > 1 else "Routing to Department"
        st.markdown(
            f"""
            <div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;padding:12px 16px;margin-bottom:12px;box-shadow:0 1px 4px rgba(0,0,0,0.04);">
                <div style="font-size:0.72rem;font-weight:700;color:#64748B;text-transform:uppercase;letter-spacing:0.8px;margin-bottom:8px;">{dept_label}</div>
                <div style="display:flex;flex-wrap:wrap;gap:6px;">{dept_tags}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── Escalation banner ────────────────────────────────────────────────────
    if escalate:
        st.markdown(
            """
            <div style="
                background:rgba(239,68,68,0.08); border:1px solid rgba(239,68,68,0.3);
                border-radius:9px; padding:10px 14px; margin-bottom:12px;
                display:flex; align-items:center; gap:8px;
            ">
                <span style="font-size:1rem;">🚨</span>
                <span style="color:#DC2626; font-weight:600; font-size:0.85rem;">
                    ESCALATION REQUIRED — Needs immediate senior attention.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── Confidence ───────────────────────────────────────────────────────────
    st.markdown(
        '<p style="font-size:0.78rem; font-weight:600; color:#64748B; '
        'text-transform:uppercase; letter-spacing:0.6px; margin:0 0 4px 0;">Confidence</p>',
        unsafe_allow_html=True,
    )
    st.progress(confidence, text=conf_str)

    # ── Reasoning ────────────────────────────────────────────────────────────
    st.markdown(
        f"""
        <div style="margin-top:14px;">
            <p style="font-size:0.78rem; font-weight:600; color:#64748B;
               text-transform:uppercase; letter-spacing:0.6px; margin:0 0 6px 0;">
               Classification Reasoning
            </p>
            <div style="
                background:#F8FAFC; border:1px solid #E2E8F0;
                border-left:3px solid #F59E0B;
                border-radius:0 8px 8px 0;
                padding:12px 14px; color:#374151;
                font-size:0.88rem; line-height:1.6;
            ">{reasoning}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Suggested resolution ─────────────────────────────────────────────────
    st.markdown(
        f"""
        <div style="margin-top:14px;">
            <p style="font-size:0.78rem; font-weight:600; color:#64748B;
               text-transform:uppercase; letter-spacing:0.6px; margin:0 0 6px 0;">
               Suggested Resolution
            </p>
            <div style="
                background:rgba(245,158,11,0.05); border:1px solid rgba(245,158,11,0.25);
                border-radius:8px; padding:12px 14px;
                color:#92400E; font-size:0.88rem; line-height:1.6;
            ">💡 {resolution}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
