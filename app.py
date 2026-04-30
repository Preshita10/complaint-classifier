"""ComplaintIQ — Customer Complaint Classifier."""

from __future__ import annotations

import datetime
import os
import random
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ─── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ComplaintIQ",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── CSS — Light Professional Theme ─────────────────────────────────────────
st.markdown(
    """
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
        .stApp { background-color: #F1F5F9; }
        ::-webkit-scrollbar { width: 5px; }
        ::-webkit-scrollbar-track { background: #F1F5F9; }
        ::-webkit-scrollbar-thumb { background: #CBD5E1; border-radius: 4px; }

        /* ── Hide sidebar completely ─── */
        [data-testid="stSidebar"],
        [data-testid="stSidebarNav"],
        [data-testid="collapsedControl"],
        [data-testid="stSidebarCollapsedControl"],
        button[kind="header"] { display: none !important; }

        /* ── Main content ─── */
        .block-container {
            padding-top: 1.5rem !important;
            padding-bottom: 2rem !important;
            max-width: 1200px;
        }

        /* ── App header ─── */
        .app-header {
            background: linear-gradient(135deg, #1E3A5F 0%, #2D5086 100%);
            padding: 18px 28px;
            border-radius: 14px;
            margin-bottom: 20px;
            box-shadow: 0 4px 20px rgba(30,58,95,0.30);
            display: flex;
            align-items: center;
            gap: 14px;
        }
        .app-header h1 {
            color: #fff;
            font-size: 1.6rem;
            font-weight: 700;
            margin: 0;
            letter-spacing: -0.3px;
        }

        /* ── Tabs ─── */
        .stTabs [data-baseweb="tab-list"] {
            background: #FFFFFF;
            border-radius: 10px;
            padding: 4px;
            border: 1px solid #E2E8F0;
            gap: 2px;
            box-shadow: 0 1px 4px rgba(0,0,0,0.06);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 7px;
            color: #64748B;
            font-weight: 500;
            font-size: 0.88rem;
            padding: 8px 18px;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #1E3A5F, #2D5086) !important;
            color: #FFFFFF !important;
        }
        .stTabs [data-baseweb="tab-panel"] { padding-top: 20px; }

        /* ── White section cards ─── */
        .section-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 20px 24px;
            margin-bottom: 16px;
            box-shadow: 0 1px 6px rgba(0,0,0,0.05);
        }

        /* ── Primary button ─── */
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #F59E0B, #D97706);
            color: #1E293B;
            border: none;
            border-radius: 9px;
            font-weight: 700;
            font-size: 0.95rem;
            padding: 10px 24px;
            box-shadow: 0 3px 12px rgba(245,158,11,0.40);
            transition: all 0.2s ease;
        }
        .stButton > button[kind="primary"]:hover {
            box-shadow: 0 6px 20px rgba(245,158,11,0.55);
            transform: translateY(-1px);
        }

        /* ── Quick-fill buttons ─── */
        div[data-testid="column"] .stButton > button {
            background: #FFFFFF;
            border: 1.5px solid #E2E8F0;
            color: #475569;
            font-size: 0.82rem;
            font-weight: 500;
            padding: 8px 12px;
            border-radius: 8px;
            width: 100%;
            text-align: left;
            transition: all 0.15s ease;
        }
        div[data-testid="column"] .stButton > button:hover {
            background: #FFFBEB;
            border-color: #F59E0B;
            color: #92400E;
        }

        /* ── Text area ─── */
        .stTextArea textarea {
            background: #FFFFFF;
            border: 1.5px solid #E2E8F0;
            border-radius: 10px;
            color: #1E293B;
            font-size: 0.92rem;
            font-family: 'Inter', sans-serif;
        }
        .stTextArea textarea:focus {
            border-color: #F59E0B;
            box-shadow: 0 0 0 3px rgba(245,158,11,0.15);
        }

        .stAlert { border-radius: 10px; }

        [data-testid="stDataFrame"] {
            border-radius: 10px;
            overflow: hidden;
            border: 1px solid #E2E8F0;
        }

        h3 { color: #1E293B; font-weight: 600; font-size: 1.05rem; margin-bottom: 12px; }

        /* ── Fade-in for results ─── */
        @keyframes fadeInUp {
            from { opacity: 0; transform: translateY(10px); }
            to   { opacity: 1; transform: translateY(0); }
        }
        .result-fade {
            animation: fadeInUp 0.4s ease forwards;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Paths ───────────────────────────────────────────────────────────────────
FAISS_PATH  = "indexes/faiss_index.bin"
TFIDF_BASE  = "indexes/tfidf"
LOOKUP_PATH = "indexes/complaints_indexed.pkl"
DATA_PATH   = "data/complaints.csv"

faiss_weight = 0.6
tfidf_weight = 0.4
top_k        = 5
temperature  = 0.3


def _check_faiss() -> bool:
    return Path(FAISS_PATH).exists()


def _check_tfidf() -> bool:
    return (
        Path(f"{TFIDF_BASE}_vectorizer.pkl").exists()
        and Path(f"{TFIDF_BASE}_matrix.pkl").exists()
    )


def _check_llm() -> bool:
    return bool(os.getenv("GROQ_API_KEY"))


@st.cache_resource(show_spinner=False)
def _load_indexes():
    import pickle
    from src.faiss_retriever import load_index
    from src.tfidf_retriever import load_tfidf
    faiss_index = load_index(FAISS_PATH)
    vectorizer, tfidf_matrix = load_tfidf(TFIDF_BASE)
    with open(LOOKUP_PATH, "rb") as f:
        lookup_df = pickle.load(f)
    return faiss_index, vectorizer, tfidf_matrix, lookup_df


def _next_ticket_id() -> str:
    if "ticket_counter" not in st.session_state:
        st.session_state.ticket_counter = random.randint(1000, 1999)
    tid = f"CC-{datetime.datetime.now().year}-{st.session_state.ticket_counter:04d}"
    st.session_state.ticket_counter += 1
    return tid


def _init_session() -> None:
    if "session_history" not in st.session_state:
        st.session_state.session_history = []


_init_session()
faiss_ok = _check_faiss()
tfidf_ok = _check_tfidf()
llm_ok   = _check_llm()

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="app-header">
        <span style="font-size:2rem;">🎯</span>
        <h1>ComplaintIQ</h1>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 Classify Complaint", "📊 Session Analytics", "📂 Bulk Upload"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Classify
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    if not (faiss_ok and tfidf_ok):
        st.warning("Indexes not found. Run `python build_indexes.py` first.", icon="⚠️")

    st.markdown('<div class="section-card">', unsafe_allow_html=True)

    st.markdown(
        '<p style="font-size:0.8rem; font-weight:600; color:#64748B; '
        'text-transform:uppercase; letter-spacing:0.8px; margin-bottom:10px;">'
        'QUICK EXAMPLES — click to fill</p>',
        unsafe_allow_html=True,
    )

    EXAMPLES = [
        "My invoice is wrong and I was charged twice",
        "App won't load on my phone",
        "Package never arrived — 2 weeks late",
        "Wrong item delivered in my order",
        "Can't reset my password, locked out",
        "Service down for hours, losing business",
    ]
    ex_cols = st.columns(3)
    for i, example in enumerate(EXAMPLES):
        with ex_cols[i % 3]:
            if st.button(example, key=f"ex_{i}"):
                st.session_state.complaint_input_area = example

    st.markdown("<br>", unsafe_allow_html=True)

    complaint_text = st.text_area(
        "Enter customer complaint:",
        height=130,
        placeholder="Type or paste a customer complaint here, or click an example above...",
        key="complaint_input_area",
    )

    classify_btn = st.button("🚀 Classify Complaint", type="primary", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Results ──────────────────────────────────────────────────────────────
    if classify_btn:
        if not complaint_text.strip():
            st.error("Please enter a complaint before classifying.")
        elif not (faiss_ok and tfidf_ok):
            st.error("Indexes are not ready. Run `python build_indexes.py` first.")
        else:
            with st.spinner("Classifying complaint…"):
                try:
                    from src.hybrid_retriever import retrieve
                    from src.llm_classifier import classify
                    from src.prompt_builder import build_classification_prompt

                    t0         = time.time()
                    ticket_id  = _next_ticket_id()
                    retrieved  = retrieve(
                        complaint_text, k=top_k,
                        faiss_weight=faiss_weight, tfidf_weight=tfidf_weight,
                    )
                    prompt  = build_classification_prompt(complaint_text, retrieved)
                    result  = classify(prompt, query=complaint_text, temperature=temperature)
                    elapsed = time.time() - t0

                    # Save to session history
                    st.session_state.session_history.append({
                        "ticket_id":   ticket_id,
                        "complaint":   complaint_text[:80] + ("…" if len(complaint_text) > 80 else ""),
                        "categories":  ", ".join(result.get("categories", [])),
                        "departments": ", ".join(result.get("departments", [])),
                        "priority":    result.get("priority", ""),
                        "escalate":    result.get("escalate", False),
                        "confidence":  result.get("confidence", 0.0),
                        "time":        datetime.datetime.now().strftime("%H:%M:%S"),
                    })

                    st.success(f"✅ Classified in {elapsed:.2f}s · Ticket {ticket_id}")

                    st.markdown('<div class="result-fade">', unsafe_allow_html=True)
                    res_col, ret_col = st.columns([1, 1], gap="large")
                    with res_col:
                        from components.result_card import render_result_card
                        render_result_card(result, ticket_id=ticket_id)
                    with ret_col:
                        from components.similar_complaints import render_similar_complaints
                        render_similar_complaints(retrieved)
                    st.markdown('</div>', unsafe_allow_html=True)

                except Exception as e:
                    st.error(f"Classification failed: {e}")
                    st.exception(e)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Session Analytics
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    history = st.session_state.get("session_history", [])

    if not history:
        st.markdown(
            """
            <div style="
                text-align:center; padding:60px 20px;
                background:#FFFFFF; border:1px solid #E2E8F0;
                border-radius:14px; box-shadow:0 1px 6px rgba(0,0,0,0.05);
            ">
                <div style="font-size:3rem; margin-bottom:14px;">📋</div>
                <div style="font-size:1.1rem; font-weight:600; color:#1E293B; margin-bottom:8px;">
                    No complaints classified yet
                </div>
                <div style="font-size:0.88rem; color:#94A3B8;">
                    Go to the <strong>Classify Complaint</strong> tab and submit a complaint
                    to start seeing analytics here.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        hist_df = pd.DataFrame(history)

        total      = len(hist_df)
        high_cnt   = int((hist_df["priority"] == "High").sum())
        esc_cnt    = int(hist_df["escalate"].sum())
        avg_conf   = hist_df["confidence"].mean()

        # ── KPI cards ────────────────────────────────────────────────────────
        k1, k2, k3, k4 = st.columns(4, gap="medium")

        def _kpi(title, value, sub, color):
            return f"""
            <div style="
                background:#FFFFFF; border:1px solid #E2E8F0;
                border-top:3px solid {color}; border-radius:12px;
                padding:16px 18px; box-shadow:0 1px 6px rgba(0,0,0,0.05); height:100%;
            ">
                <div style="font-size:0.7rem; font-weight:600; color:#64748B;
                     text-transform:uppercase; letter-spacing:0.7px; margin-bottom:6px;">{title}</div>
                <div style="font-size:1.8rem; font-weight:700; color:#1E293B;
                     line-height:1; margin-bottom:4px;">{value}</div>
                <div style="font-size:0.76rem; color:#94A3B8;">{sub}</div>
            </div>"""

        with k1:
            st.markdown(_kpi("Total Classified", f"{total:,}", "this session", "#1E3A5F"),
                        unsafe_allow_html=True)
        with k2:
            pct = f"{high_cnt/total*100:.0f}% of total"
            st.markdown(_kpi("High Priority", f"{high_cnt:,}", pct, "#EF4444"),
                        unsafe_allow_html=True)
        with k3:
            st.markdown(_kpi("Escalated", f"{esc_cnt:,}", "need senior attention", "#F59E0B"),
                        unsafe_allow_html=True)
        with k4:
            st.markdown(_kpi("Avg Confidence", f"{avg_conf*100:.0f}%", "model certainty", "#10B981"),
                        unsafe_allow_html=True)

        st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

        # ── Charts ───────────────────────────────────────────────────────────
        chart_l, chart_r = st.columns(2, gap="large")

        CHART_LAYOUT = dict(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", color="#374151", size=12),
            margin=dict(t=32, b=16, l=16, r=16),
        )

        with chart_l:
            st.markdown(
                '<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:12px; '
                'padding:16px 18px; box-shadow:0 1px 6px rgba(0,0,0,0.05);">',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<p style="font-size:0.8rem; font-weight:600; color:#374151; margin:0 0 12px 0;">'
                'Issues by Category (this session)</p>',
                unsafe_allow_html=True,
            )
            # Explode multi-label categories
            all_cats = []
            for row in history:
                for cat in row["categories"].split(", "):
                    if cat.strip():
                        all_cats.append(cat.strip())
            cat_series = pd.Series(all_cats).value_counts().reset_index()
            cat_series.columns = ["Category", "Count"]

            CATEGORY_COLORS = {
                "Billing Issue": "#1E3A5F", "Technical Support": "#0891B2",
                "Delivery Problem": "#F59E0B", "Product Defect": "#EF4444",
                "Refund Request": "#10B981", "Account Access": "#2D5086",
                "Service Outage": "#F97316", "General Inquiry": "#64748B",
            }
            fig_cat = px.bar(
                cat_series, x="Count", y="Category", orientation="h",
                color="Category", color_discrete_map=CATEGORY_COLORS, text="Count",
            )
            fig_cat.update_traces(textposition="outside",
                                  textfont=dict(size=11, color="#374151"),
                                  marker_line_width=0)
            fig_cat.update_layout(
                **CHART_LAYOUT, height=280, showlegend=False,
                xaxis=dict(showgrid=True, gridcolor="#F1F5F9", zeroline=False,
                           title="", tickfont=dict(size=11)),
                yaxis=dict(showgrid=False, title="", tickfont=dict(size=11)),
            )
            st.plotly_chart(fig_cat, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with chart_r:
            st.markdown(
                '<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:12px; '
                'padding:16px 18px; box-shadow:0 1px 6px rgba(0,0,0,0.05);">',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<p style="font-size:0.8rem; font-weight:600; color:#374151; margin:0 0 12px 0;">'
                'Priority Distribution (this session)</p>',
                unsafe_allow_html=True,
            )
            pri_counts = hist_df["priority"].value_counts().reset_index()
            pri_counts.columns = ["Priority", "Count"]
            fig_pri = px.pie(
                pri_counts, names="Priority", values="Count",
                color="Priority",
                color_discrete_map={"High": "#EF4444", "Medium": "#F59E0B", "Low": "#22C55E"},
                hole=0.52,
            )
            fig_pri.update_traces(
                textposition="outside", textinfo="label+percent",
                textfont=dict(size=12),
                marker=dict(line=dict(color="#FFFFFF", width=3)),
                pull=[0.04, 0.04, 0.04],
            )
            fig_pri.update_layout(
                **CHART_LAYOUT, height=280,
                showlegend=True,
                legend=dict(orientation="v", yanchor="middle", y=0.5,
                            xanchor="right", x=1.12, font=dict(size=11),
                            bgcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(fig_pri, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

        # ── Session history table ─────────────────────────────────────────────
        st.markdown(
            '<div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:12px; '
            'padding:16px 18px; box-shadow:0 1px 6px rgba(0,0,0,0.05);">',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p style="font-size:0.8rem; font-weight:600; color:#374151; margin:0 0 12px 0;">'
            'Session History</p>',
            unsafe_allow_html=True,
        )

        display_df = pd.DataFrame(history)[
            ["ticket_id", "complaint", "categories", "departments", "priority", "confidence", "time"]
        ].rename(columns={
            "ticket_id":   "Ticket",
            "complaint":   "Complaint",
            "categories":  "Category / Issue",
            "departments": "Routed To",
            "priority":    "Priority",
            "confidence":  "Confidence",
            "time":        "Time",
        })
        display_df["Confidence"] = display_df["Confidence"].apply(lambda x: f"{x*100:.0f}%")

        st.dataframe(
            display_df.iloc[::-1],  # newest first
            use_container_width=True,
            height=320,
        )
        st.markdown("</div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Bulk Upload
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### 📂 Bulk Complaint Upload")
    st.markdown(
        '<p style="color:#64748B; font-size:0.88rem;">'
        'Upload a CSV file with a <code>complaint_text</code> column to classify all rows at once. '
        'Each complaint will receive a unique ticket ID and be routed to the correct department(s).</p>',
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    st.markdown('</div>', unsafe_allow_html=True)

    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded, quotechar='"', on_bad_lines='skip')
            if "complaint_text" not in batch_df.columns:
                st.error("CSV must contain a `complaint_text` column.")
            elif not (faiss_ok and tfidf_ok):
                st.error("Indexes are not ready. Run `python build_indexes.py` first.")
            else:
                st.info(f"Found {len(batch_df)} complaints. Starting classification…")

                from src.hybrid_retriever import retrieve
                from src.llm_classifier import classify
                from src.prompt_builder import build_classification_prompt

                results_rows = []
                progress_bar = st.progress(0, text="Classifying complaints…")
                total = len(batch_df)

                for i, row in batch_df.iterrows():
                    text = str(row["complaint_text"])
                    try:
                        retrieved = retrieve(
                            text, k=3,
                            faiss_weight=faiss_weight, tfidf_weight=tfidf_weight,
                        )
                        prompt = build_classification_prompt(text, retrieved)
                        res = classify(prompt, query=text, temperature=temperature)
                    except Exception:
                        res = {
                            "categories": ["General Inquiry"],
                            "primary_category": "General Inquiry",
                            "departments": ["Customer Service Team"],
                            "priority": "Low",
                            "confidence": 0.0,
                            "reasoning": "Classification failed.",
                            "suggested_resolution": "Manual review required.",
                            "escalate": False,
                        }

                    tid = _next_ticket_id()
                    results_rows.append({
                        "ticket_id":   tid,
                        "complaint_text": text,
                        "categories":  ", ".join(res.get("categories", [])),
                        "departments": ", ".join(res.get("departments", [])),
                        "priority":    res.get("priority", ""),
                        "confidence":  res.get("confidence", 0.0),
                        "escalate":    res.get("escalate", False),
                        "suggested_resolution": res.get("suggested_resolution", ""),
                    })
                    progress_bar.progress((i + 1) / total, text=f"Classified {i+1}/{total}…")

                progress_bar.empty()
                results_df = pd.DataFrame(results_rows)
                st.success(f"✅ Classified {len(results_df)} complaints.")

                st.markdown('<div class="section-card">', unsafe_allow_html=True)
                st.dataframe(
                    results_df[["ticket_id", "complaint_text", "categories",
                                "departments", "priority", "confidence", "escalate"]],
                    use_container_width=True,
                    height=320,
                )
                st.markdown('</div>', unsafe_allow_html=True)

                col_chart, col_dl = st.columns([2, 1], gap="large")
                with col_chart:
                    all_cats = []
                    for c in results_df["categories"]:
                        for cat in c.split(", "):
                            if cat.strip():
                                all_cats.append(cat.strip())
                    cat_dist = pd.Series(all_cats).value_counts().reset_index()
                    cat_dist.columns = ["Category", "Count"]
                    fig = px.pie(
                        cat_dist, names="Category", values="Count",
                        title="Predicted Category Distribution",
                        hole=0.45,
                        color_discrete_sequence=px.colors.qualitative.Pastel,
                    )
                    fig.update_traces(textposition="outside", textinfo="label+percent")
                    fig.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        height=380,
                        margin=dict(t=40, b=20, l=20, r=20),
                        legend=dict(orientation="v", font=dict(size=11)),
                        title_font=dict(size=14, color="#1E293B"),
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with col_dl:
                    st.markdown("<br><br>", unsafe_allow_html=True)
                    csv_bytes = results_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Download Results CSV",
                        data=csv_bytes,
                        file_name="batch_classification_results.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

        except Exception as e:
            st.error(f"Error processing batch file: {e}")
            st.exception(e)
