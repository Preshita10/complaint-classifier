"""Metrics panel — analytics dashboard, light theme."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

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
PRIORITY_COLORS = {"High": "#EF4444", "Medium": "#F59E0B", "Low": "#22C55E"}

CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#374151", size=12),
    margin=dict(t=32, b=16, l=16, r=16),
)


def _card(title: str, value: str, subtitle: str = "", color: str = "#4F46E5") -> str:
    return f"""
    <div style="
        background:#FFFFFF;
        border:1px solid #E2E8F0;
        border-top:3px solid {color};
        border-radius:12px;
        padding:18px 20px;
        box-shadow:0 1px 6px rgba(0,0,0,0.05);
        height:100%;
    ">
        <div style="font-size:0.72rem; font-weight:600; color:#64748B;
             text-transform:uppercase; letter-spacing:0.7px; margin-bottom:8px;">
            {title}
        </div>
        <div style="font-size:1.9rem; font-weight:700; color:#1E293B;
             line-height:1; margin-bottom:4px;">{value}</div>
        <div style="font-size:0.78rem; color:#94A3B8;">{subtitle}</div>
    </div>
    """


def render_metrics_panel(df: pd.DataFrame) -> None:
    """Render the full analytics dashboard."""
    total      = len(df)
    categories = df["category"].nunique()
    high_pri   = int((df["priority"] == "High").sum())
    low_pri    = int((df["priority"] == "Low").sum())

    # ── Row 1: KPI cards ─────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        st.markdown(_card("Total Complaints", f"{total:,}", "in dataset", "#4F46E5"),
                    unsafe_allow_html=True)
    with c2:
        st.markdown(_card("Categories", str(categories), "distinct types", "#0891B2"),
                    unsafe_allow_html=True)
    with c3:
        pct = f"{high_pri/total*100:.0f}% of total"
        st.markdown(_card("High Priority", f"{high_pri:,}", pct, "#EF4444"),
                    unsafe_allow_html=True)
    with c4:
        pct2 = f"{low_pri/total*100:.0f}% of total"
        st.markdown(_card("Low Priority", f"{low_pri:,}", pct2, "#22C55E"),
                    unsafe_allow_html=True)

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    # ── Row 2: Bar chart + Pie chart ─────────────────────────────────────────
    col_bar, col_pie = st.columns(2, gap="large")

    with col_bar:
        st.markdown(
            '<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:12px; '
            'padding:18px 20px; box-shadow:0 1px 6px rgba(0,0,0,0.05);">',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p style="font-size:0.8rem; font-weight:600; color:#374151; margin:0 0 12px 0;">'
            'Complaints by Category</p>',
            unsafe_allow_html=True,
        )
        cat_df = df["category"].value_counts().reset_index()
        cat_df.columns = ["Category", "Count"]

        fig_bar = px.bar(
            cat_df, x="Count", y="Category", orientation="h",
            color="Category",
            color_discrete_map=CATEGORY_COLORS,
            text="Count",
        )
        fig_bar.update_traces(
            textposition="outside",
            textfont=dict(size=11, color="#374151"),
            marker_line_width=0,
        )
        fig_bar.update_layout(
            **CHART_LAYOUT,
            height=320,
            showlegend=False,
            xaxis=dict(showgrid=True, gridcolor="#F1F5F9", zeroline=False,
                       title="", tickfont=dict(size=11)),
            yaxis=dict(showgrid=False, title="", tickfont=dict(size=11)),
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_pie:
        st.markdown(
            '<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:12px; '
            'padding:18px 20px; box-shadow:0 1px 6px rgba(0,0,0,0.05);">',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p style="font-size:0.8rem; font-weight:600; color:#374151; margin:0 0 12px 0;">'
            'Priority Distribution</p>',
            unsafe_allow_html=True,
        )
        pri_df = df["priority"].value_counts().reset_index()
        pri_df.columns = ["Priority", "Count"]

        fig_pie = px.pie(
            pri_df, names="Priority", values="Count",
            color="Priority",
            color_discrete_map=PRIORITY_COLORS,
            hole=0.52,
        )
        fig_pie.update_traces(
            textposition="outside",
            textinfo="label+percent",
            textfont=dict(size=12),
            marker=dict(line=dict(color="#FFFFFF", width=3)),
            pull=[0.04, 0.04, 0.04],
        )
        fig_pie.update_layout(
            **CHART_LAYOUT,
            height=320,
            showlegend=True,
            legend=dict(
                orientation="v",
                yanchor="middle", y=0.5,
                xanchor="right", x=1.12,
                font=dict(size=11),
                bgcolor="rgba(0,0,0,0)",
            ),
        )
        st.plotly_chart(fig_pie, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    # ── Row 3: Heatmap + Data table ──────────────────────────────────────────
    col_heat, col_tbl = st.columns(2, gap="large")

    with col_heat:
        st.markdown(
            '<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:12px; '
            'padding:18px 20px; box-shadow:0 1px 6px rgba(0,0,0,0.05);">',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p style="font-size:0.8rem; font-weight:600; color:#374151; margin:0 0 12px 0;">'
            'Category × Priority Heatmap</p>',
            unsafe_allow_html=True,
        )
        pivot = df.pivot_table(
            index="category", columns="priority",
            values="complaint_text", aggfunc="count", fill_value=0,
        )
        for col in ["Low", "Medium", "High"]:
            if col not in pivot.columns:
                pivot[col] = 0
        pivot = pivot[["Low", "Medium", "High"]]

        fig_heat = go.Figure(data=go.Heatmap(
            z=pivot.values,
            x=["Low", "Medium", "High"],
            y=pivot.index.tolist(),
            colorscale=[[0, "#EFF6FF"], [0.5, "#2D5086"], [1, "#1E3A5F"]],
            text=pivot.values,
            texttemplate="%{text}",
            textfont=dict(size=13, color="#1E293B"),
            hovertemplate="Category: %{y}<br>Priority: %{x}<br>Count: %{z}<extra></extra>",
            showscale=False,
        ))
        fig_heat.update_layout(
            **CHART_LAYOUT,
            height=320,
            xaxis=dict(title="Priority", tickfont=dict(size=12), side="bottom"),
            yaxis=dict(title="", tickfont=dict(size=11), autorange="reversed"),
        )
        st.plotly_chart(fig_heat, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_tbl:
        st.markdown(
            '<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:12px; '
            'padding:18px 20px; box-shadow:0 1px 6px rgba(0,0,0,0.05);">',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p style="font-size:0.8rem; font-weight:600; color:#374151; margin:0 0 12px 0;">'
            'Dataset Explorer</p>',
            unsafe_allow_html=True,
        )
        st.dataframe(
            df[["complaint_text", "category", "priority", "sub_category"]].rename(columns={
                "complaint_text": "Complaint",
                "category":       "Category",
                "priority":       "Priority",
                "sub_category":   "Sub-Category",
            }),
            use_container_width=True,
            height=280,
        )
        st.markdown(
            f'<p style="font-size:0.75rem; color:#94A3B8; margin-top:6px;">'
            f'{total} rows · {categories} categories</p>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)
