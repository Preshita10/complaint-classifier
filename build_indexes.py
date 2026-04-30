"""Index builder — run this once before starting the Streamlit app.

Usage:
    python build_indexes.py

This script:
  1. Loads complaints.csv
  2. Cleans and embeds all complaint texts
  3. Builds and saves the FAISS index
  4. Builds and saves the TF-IDF model
  5. Saves the complaint lookup table
  6. Prints a rich-formatted summary
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table

load_dotenv()

from src.faiss_retriever import build_index, save_index
from src.preprocessor import batch_embed, clean_text
from src.tfidf_retriever import build_tfidf, save_tfidf
from src.utils import load_dataset

console = Console()

DATA_PATH = "data/complaints.csv"
FAISS_PATH = "indexes/faiss_index.bin"
TFIDF_BASE = "indexes/tfidf"
LOOKUP_PATH = "indexes/complaints_indexed.pkl"


def main() -> None:
    """Run the full index building pipeline."""
    start_time = time.time()

    console.print(
        Panel.fit(
            "[bold cyan]ComplaintIQ — Index Builder[/bold cyan]\n"
            "[dim]Building FAISS + TF-IDF indexes from complaints dataset[/dim]",
            border_style="cyan",
        )
    )

    # Step 1: Load dataset
    console.print("\n[bold]Step 1/6[/bold] Loading dataset...")
    df = load_dataset(DATA_PATH)
    console.print(f"  [green]✓[/green] Loaded [bold]{len(df)}[/bold] complaints from [cyan]{DATA_PATH}[/cyan]")

    # Step 2: Clean texts
    console.print("\n[bold]Step 2/6[/bold] Cleaning complaint texts...")
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Cleaning...", total=len(df))
        cleaned_texts = []
        for text in df["complaint_text"]:
            cleaned_texts.append(clean_text(text))
            progress.advance(task)
    console.print(f"  [green]✓[/green] Cleaned {len(cleaned_texts)} complaint texts")

    # Step 3: Generate embeddings
    console.print("\n[bold]Step 3/6[/bold] Generating sentence embeddings (this may take a minute)...")
    embed_start = time.time()
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        progress.add_task("Embedding with all-MiniLM-L6-v2...", total=None)
        embeddings = batch_embed(list(df["complaint_text"]))
    embed_time = time.time() - embed_start
    console.print(
        f"  [green]✓[/green] Generated embeddings: shape={embeddings.shape}, "
        f"time={embed_time:.1f}s"
    )

    # Step 4: Build and save FAISS index
    console.print("\n[bold]Step 4/6[/bold] Building FAISS index...")
    faiss_index = build_index(embeddings)
    save_index(faiss_index, FAISS_PATH)
    faiss_size = Path(FAISS_PATH).stat().st_size / 1024
    console.print(
        f"  [green]✓[/green] FAISS index saved → [cyan]{FAISS_PATH}[/cyan] "
        f"([bold]{faiss_size:.1f} KB[/bold], {faiss_index.ntotal} vectors)"
    )

    # Step 5: Build and save TF-IDF
    console.print("\n[bold]Step 5/6[/bold] Building TF-IDF model...")
    vectorizer, tfidf_matrix = build_tfidf(cleaned_texts)
    save_tfidf(vectorizer, tfidf_matrix, TFIDF_BASE)
    vec_size = Path(f"{TFIDF_BASE}_vectorizer.pkl").stat().st_size / 1024
    mat_size = Path(f"{TFIDF_BASE}_matrix.pkl").stat().st_size / 1024
    console.print(
        f"  [green]✓[/green] TF-IDF saved → vectorizer={vec_size:.1f} KB, "
        f"matrix={mat_size:.1f} KB"
    )

    # Step 6: Save lookup table
    console.print("\n[bold]Step 6/6[/bold] Saving complaint lookup table...")
    with open(LOOKUP_PATH, "wb") as f:
        pickle.dump(df, f)
    lookup_size = Path(LOOKUP_PATH).stat().st_size / 1024
    console.print(
        f"  [green]✓[/green] Lookup table saved → [cyan]{LOOKUP_PATH}[/cyan] "
        f"([bold]{lookup_size:.1f} KB[/bold])"
    )

    # Summary table
    total_time = time.time() - start_time
    category_counts = df["category"].value_counts()

    table = Table(title="\n[bold cyan]Index Build Summary[/bold cyan]", border_style="cyan")
    table.add_column("Category", style="bold white")
    table.add_column("Count", justify="right", style="green")
    table.add_column("% of Total", justify="right", style="dim")

    for cat, count in category_counts.items():
        pct = count / len(df) * 100
        table.add_row(cat, str(count), f"{pct:.1f}%")

    table.add_section()
    table.add_row("[bold]TOTAL[/bold]", f"[bold]{len(df)}[/bold]", "100%")

    console.print(table)

    stats_table = Table(title="[bold cyan]Index Files[/bold cyan]", border_style="green")
    stats_table.add_column("File", style="cyan")
    stats_table.add_column("Size", justify="right")
    stats_table.add_column("Status", justify="center")

    stats_table.add_row(FAISS_PATH, f"{faiss_size:.1f} KB", "[green]✓ Ready[/green]")
    stats_table.add_row(f"{TFIDF_BASE}_vectorizer.pkl", f"{vec_size:.1f} KB", "[green]✓ Ready[/green]")
    stats_table.add_row(f"{TFIDF_BASE}_matrix.pkl", f"{mat_size:.1f} KB", "[green]✓ Ready[/green]")
    stats_table.add_row(LOOKUP_PATH, f"{lookup_size:.1f} KB", "[green]✓ Ready[/green]")

    console.print(stats_table)

    console.print(
        Panel.fit(
            f"[bold green]✅ All indexes built successfully[/bold green]\n"
            f"Total time: [bold]{total_time:.1f}s[/bold]  |  "
            f"Complaints indexed: [bold]{len(df)}[/bold]\n\n"
            f"[dim]Run the app with:[/dim]\n"
            f"[bold cyan]streamlit run app.py[/bold cyan]  [dim](or)[/dim]  "
            f"[bold cyan]docker compose up[/bold cyan]",
            border_style="green",
        )
    )


if __name__ == "__main__":
    main()
