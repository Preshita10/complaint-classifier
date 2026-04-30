"""ComplaintIQ — Automated Evaluation Suite.

Run this script to verify that every component of the system is working correctly.

Usage:
    python evaluate.py

Exits with code 0 if all checks pass, 1 if any fail.
"""

from __future__ import annotations

import pickle
import sys
import traceback
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

load_dotenv()

console = Console()

# ─── Paths ──────────────────────────────────────────────────────────────────
DATA_PATH = "data/complaints.csv"
FAISS_PATH = "indexes/faiss_index.bin"
TFIDF_BASE = "indexes/tfidf"
LOOKUP_PATH = "indexes/complaints_indexed.pkl"
REQUIRED_COLUMNS = {"complaint_text", "category", "sub_category", "resolution", "priority"}

# ─── Result tracking ────────────────────────────────────────────────────────
results: list[tuple[str, str, bool, str]] = []  # (check_id, name, passed, message)


def check(check_id: str, name: str):
    """Decorator that wraps a check function and records its result."""
    def decorator(fn):
        def wrapper():
            try:
                fn()
                results.append((check_id, name, True, ""))
            except Exception as e:
                results.append((check_id, name, False, str(e)))
        return wrapper
    return decorator


# ════════════════════════════════════════════════════════════════════════════
# SECTION A — Data & Indexes
# ════════════════════════════════════════════════════════════════════════════

@check("DATA-01", "complaints.csv exists and has required columns")
def check_data_01():
    import pandas as pd
    assert Path(DATA_PATH).exists(), f"File not found: {DATA_PATH}"
    df = pd.read_csv(DATA_PATH)
    missing = REQUIRED_COLUMNS - set(df.columns)
    assert not missing, f"Missing columns: {missing}"


@check("DATA-02", "Dataset has at least 100 rows")
def check_data_02():
    import pandas as pd
    df = pd.read_csv(DATA_PATH)
    assert len(df) >= 100, f"Only {len(df)} rows found (need ≥ 100)"


@check("INDEX-01", "FAISS index file exists and loads without error")
def check_index_01():
    from src.faiss_retriever import load_index
    assert Path(FAISS_PATH).exists(), f"FAISS index not found: {FAISS_PATH}"
    index = load_index(FAISS_PATH)
    assert index is not None, "Index loaded as None"


@check("INDEX-02", "FAISS index dimension matches embedding model (384)")
def check_index_02():
    from src.faiss_retriever import load_index
    index = load_index(FAISS_PATH)
    assert index.d == 384, f"Expected dim=384, got {index.d}"


@check("INDEX-03", "TF-IDF vectorizer loads and can transform new text")
def check_index_03():
    from src.tfidf_retriever import load_tfidf
    vectorizer, matrix = load_tfidf(TFIDF_BASE)
    result = vectorizer.transform(["billing problem overcharged invoice"])
    assert result.shape[0] == 1, "Transform returned unexpected shape"


@check("INDEX-04", "Complaint lookup table loads and row count matches FAISS index")
def check_index_04():
    from src.faiss_retriever import load_index
    index = load_index(FAISS_PATH)
    assert Path(LOOKUP_PATH).exists(), f"Lookup table not found: {LOOKUP_PATH}"
    with open(LOOKUP_PATH, "rb") as f:
        df = pickle.load(f)
    assert len(df) == index.ntotal, (
        f"Mismatch: lookup has {len(df)} rows but FAISS has {index.ntotal} vectors"
    )


# ════════════════════════════════════════════════════════════════════════════
# SECTION B — Retrieval
# ════════════════════════════════════════════════════════════════════════════

@check("FAISS-01", "FAISS query returns exactly k results")
def check_faiss_01():
    from src.faiss_retriever import load_index, query_index
    from src.preprocessor import get_embedding
    index = load_index(FAISS_PATH)
    vec = get_embedding("I was billed incorrectly")
    indices, scores = query_index(index, vec, k=5)
    assert len(indices) == 5, f"Expected 5 results, got {len(indices)}"
    assert len(scores) == 5, f"Expected 5 scores, got {len(scores)}"


@check("FAISS-02", "FAISS similarity scores are between 0 and 1")
def check_faiss_02():
    from src.faiss_retriever import load_index, query_index
    from src.preprocessor import get_embedding
    index = load_index(FAISS_PATH)
    vec = get_embedding("I was billed incorrectly")
    _, scores = query_index(index, vec, k=5)
    for s in scores:
        assert 0.0 <= s <= 1.0, f"Score out of range: {s}"


@check("TFIDF-01", "TF-IDF query returns exactly k results")
def check_tfidf_01():
    from src.tfidf_retriever import load_tfidf, query_tfidf
    vectorizer, matrix = load_tfidf(TFIDF_BASE)
    indices, scores = query_tfidf(vectorizer, matrix, "package not delivered", k=5)
    assert len(indices) == 5, f"Expected 5 results, got {len(indices)}"


@check("TFIDF-02", "TF-IDF scores are between 0 and 1")
def check_tfidf_02():
    from src.tfidf_retriever import load_tfidf, query_tfidf
    vectorizer, matrix = load_tfidf(TFIDF_BASE)
    _, scores = query_tfidf(vectorizer, matrix, "package not delivered", k=5)
    for s in scores:
        assert 0.0 <= s <= 1.0, f"Score out of range: {s}"


@check("HYBRID-01", "Hybrid retrieval fuses results and returns correct count")
def check_hybrid_01():
    from src.hybrid_retriever import retrieve
    results_list = retrieve("I cannot log into my account", k=5)
    assert len(results_list) <= 5, f"Expected ≤5 results, got {len(results_list)}"
    assert len(results_list) > 0, "No results returned"
    required_keys = {"complaint_text", "category", "similarity_score", "retrieval_source"}
    for r in results_list:
        missing = required_keys - set(r.keys())
        assert not missing, f"Result missing keys: {missing}"


@check("HYBRID-02", "Fused scores are properly normalised (no score > 1)")
def check_hybrid_02():
    from src.hybrid_retriever import retrieve
    results_list = retrieve("service is completely down and unreachable", k=5)
    for r in results_list:
        s = r["similarity_score"]
        assert s <= 1.0, f"Score exceeds 1.0: {s}"
        assert s >= 0.0, f"Negative score: {s}"


# ════════════════════════════════════════════════════════════════════════════
# SECTION C — LLM & Output
# ════════════════════════════════════════════════════════════════════════════

@check("LLM-01", "LLM classifier returns valid JSON output")
def check_llm_01():
    from src.hybrid_retriever import retrieve
    from src.llm_classifier import classify
    from src.prompt_builder import build_classification_prompt
    query = "I was charged twice for the same subscription."
    retrieved = retrieve(query, k=3)
    prompt = build_classification_prompt(query, retrieved)
    result = classify(prompt, query=query)
    assert isinstance(result, dict), f"Expected dict, got {type(result)}"


@check("LLM-02", "Output contains all required keys")
def check_llm_02():
    from src.hybrid_retriever import retrieve
    from src.llm_classifier import classify, REQUIRED_KEYS
    from src.prompt_builder import build_classification_prompt
    query = "The app keeps crashing on startup."
    retrieved = retrieve(query, k=3)
    prompt = build_classification_prompt(query, retrieved)
    result = classify(prompt, query=query)
    missing = REQUIRED_KEYS - set(result.keys())
    assert not missing, f"Missing keys: {missing}"


@check("LLM-03", "Confidence value is between 0 and 1")
def check_llm_03():
    from src.hybrid_retriever import retrieve
    from src.llm_classifier import classify
    from src.prompt_builder import build_classification_prompt
    query = "I want a refund for the defective product."
    retrieved = retrieve(query, k=3)
    prompt = build_classification_prompt(query, retrieved)
    result = classify(prompt, query=query)
    conf = float(result.get("confidence", -1))
    assert 0.0 <= conf <= 1.0, f"Confidence {conf} out of range"


@check("PIPE-01", "Full end-to-end pipeline runs on sample input without error")
def check_pipe_01():
    from src.hybrid_retriever import retrieve
    from src.llm_classifier import classify, validate_output
    from src.prompt_builder import build_classification_prompt
    sample_inputs = [
        "My package never arrived.",
        "I can't access my account.",
        "The service has been down all day.",
        "I was billed for the wrong plan.",
        "The product arrived damaged.",
    ]
    for query in sample_inputs:
        retrieved = retrieve(query, k=3)
        assert len(retrieved) > 0, f"No retrieval results for: {query}"
        prompt = build_classification_prompt(query, retrieved)
        result = classify(prompt, query=query)
        assert validate_output(result), f"Invalid output for: {query} → {result}"


# ════════════════════════════════════════════════════════════════════════════
# Runner
# ════════════════════════════════════════════════════════════════════════════

ALL_CHECKS = [
    check_data_01,
    check_data_02,
    check_index_01,
    check_index_02,
    check_index_03,
    check_index_04,
    check_faiss_01,
    check_faiss_02,
    check_tfidf_01,
    check_tfidf_02,
    check_hybrid_01,
    check_hybrid_02,
    check_llm_01,
    check_llm_02,
    check_llm_03,
    check_pipe_01,
]


def main() -> int:
    console.print(
        Panel.fit(
            "[bold cyan]ComplaintIQ — Evaluation Suite[/bold cyan]\n"
            "[dim]Running 16 automated checks across data, indexes, retrieval, and LLM[/dim]",
            border_style="cyan",
        )
    )
    console.print()

    for fn in ALL_CHECKS:
        fn()

    # Build results table
    table = Table(border_style="dim", show_header=True, header_style="bold white")
    table.add_column("Check ID", style="cyan", width=12)
    table.add_column("Description", width=55)
    table.add_column("Status", justify="center", width=10)
    table.add_column("Message", style="dim", width=40)

    passed = 0
    failed = 0

    for check_id, name, ok, msg in results:
        status = "[bold green]✅ PASS[/bold green]" if ok else "[bold red]❌ FAIL[/bold red]"
        if ok:
            passed += 1
        else:
            failed += 1
        table.add_row(check_id, name, status, msg[:80] if msg else "")

    console.print(table)

    total = passed + failed
    overall_ok = failed == 0

    console.print()
    if overall_ok:
        console.print(
            Panel.fit(
                f"[bold green]✅ READY FOR USE[/bold green]\n\n"
                f"All [bold]{total}/{total}[/bold] checks passed.\n"
                f"Run [bold cyan]streamlit run app.py[/bold cyan] to launch the application.",
                border_style="green",
            )
        )
    else:
        console.print(
            Panel.fit(
                f"[bold yellow]⚠️ NEEDS ATTENTION[/bold yellow]\n\n"
                f"[bold green]{passed}[/bold green] passed / "
                f"[bold red]{failed}[/bold red] failed / "
                f"[bold]{total}[/bold] total\n\n"
                + "\n".join(
                    f"  [red]• [{cid}] {name}:[/red] {msg}"
                    for cid, name, ok, msg in results
                    if not ok
                ),
                border_style="yellow",
            )
        )

    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
