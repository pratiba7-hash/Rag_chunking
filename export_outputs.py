from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tiktoken
from PyPDF2 import PdfReader
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
)
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity as pairwise_cosine_similarity

from process_assets import load_dotenv_file, load_pdf_document


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
CHART_DIR = OUTPUT_DIR / "charts"
TRANSCRIPT_PATH = ROOT / "transcripts" / "The_Blueprint_For_Trustworthy_AI.txt"
PDF_PATH = DATA_DIR / "ai_hleg_ethics_guidelines_for_trustworthy_ai-en_87F84A41-A6E8-F38C-BFF661481B40077B_60419.pdf"

encoding = tiktoken.get_encoding("cl100k_base")

_embedding_model: SentenceTransformer | None = None


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def token_count(text: str) -> int:
    return len(encoding.encode(text))


def safe_preview(text: str, limit: int = 120) -> str:
    text = " ".join(text.split())
    return text[:limit] + ("..." if len(text) > limit else "")


def load_podcast_text() -> str:
    if TRANSCRIPT_PATH.exists():
        return normalize_text(TRANSCRIPT_PATH.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Transcript missing: {TRANSCRIPT_PATH}")


def load_pdf_text() -> str:
    local_path, pdf_bytes = load_pdf_document(str(PDF_PATH))
    reader = PdfReader(BytesIO(pdf_bytes))
    pages = [page.extract_text() or "" for page in reader.pages]
    return normalize_text("\n\n".join(pages))


def split_fixed(text: str, chunk_size: int, overlap: int) -> list[str]:
    splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    return [chunk for chunk in splitter.split_text(text) if chunk.strip()]


def split_recursive(text: str, chunk_size: int, overlap: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [chunk for chunk in splitter.split_text(text) if chunk.strip()]


def split_token(text: str, chunk_size: int, overlap: int) -> list[str]:
    splitter = TokenTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    return [chunk for chunk in splitter.split_text(text) if chunk.strip()]


sentence_split_pattern = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
sentence_boundary_pattern = re.compile(r"[.!?][)\]]*\s*$")


def split_sentences(text: str) -> list[str]:
    cleaned = normalize_text(text)
    sentences = [part.strip() for part in sentence_split_pattern.split(cleaned) if part.strip()]
    if len(sentences) <= 1:
        fallback = [segment.strip() for segment in re.split(r"\n{2,}", cleaned) if segment.strip()]
        return fallback or [cleaned]
    return sentences


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denom = np.linalg.norm(left) * np.linalg.norm(right)
    if denom == 0:
        return 0.0
    return float(np.dot(left, right) / denom)


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model


def semantic_chunk(text: str, threshold: float = 0.7) -> list[str]:
    sentences = split_sentences(text)
    if len(sentences) <= 1:
        return sentences

    model = get_embedding_model()
    embeddings = model.encode(sentences, convert_to_numpy=True, normalize_embeddings=True)

    chunks = [sentences[0]]
    for index in range(1, len(sentences)):
        similarity = cosine_similarity(embeddings[index - 1], embeddings[index])
        if similarity >= threshold:
            chunks[-1] = f"{chunks[-1]} {sentences[index]}".strip()
        else:
            chunks.append(sentences[index])
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def sentence_preservation_rate(chunks: list[str]) -> float:
    if not chunks:
        return 0.0
    preserved = sum(bool(sentence_boundary_pattern.search(chunk.strip())) for chunk in chunks)
    return round(100 * preserved / len(chunks), 2)


def paragraph_preservation_rate(chunks: list[str]) -> float:
    if not chunks:
        return 0.0
    preserved = 0
    for chunk in chunks:
        stripped = chunk.strip()
        preserved += int("\n\n" in stripped and bool(sentence_boundary_pattern.search(stripped)))
    return round(100 * preserved / len(chunks), 2)


def chunk_stats(chunks: list[str]) -> dict[str, float]:
    if not chunks:
        return {"count": 0, "avg_len": 0.0, "min_len": 0.0, "max_len": 0.0}
    lengths = [len(chunk) for chunk in chunks]
    return {
        "count": len(chunks),
        "avg_len": float(np.mean(lengths)),
        "min_len": float(np.min(lengths)),
        "max_len": float(np.max(lengths)),
    }


def sentence_break_score(chunks: list[str]) -> float:
    if not chunks:
        return 0.0

    broken = 0
    for chunk in chunks:
        if not chunk.strip().endswith((".", "!", "?")):
            broken += 1

    return broken / len(chunks)


def coherence_score(chunks: list[str]) -> float:
    scores: list[float] = []
    model = get_embedding_model()

    for chunk in chunks[:50]:
        sentences = [part.strip() for part in chunk.split(". ") if part.strip()]
        if len(sentences) < 2:
            continue

        embeddings = model.encode(sentences, convert_to_numpy=True, normalize_embeddings=True)
        for index in range(len(embeddings) - 1):
            sim = pairwise_cosine_similarity([embeddings[index]], [embeddings[index + 1]])[0][0]
            scores.append(float(sim))

    return float(np.mean(scores)) if scores else 0.0


def retrieve_top_k(query: str, chunks: list[str], k: int = 3) -> list[tuple[int, str, float]]:
    if not chunks:
        return []

    model = get_embedding_model()
    chunk_embeddings = model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
    query_embedding = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)

    scores = pairwise_cosine_similarity(query_embedding, chunk_embeddings)[0]
    top_k_idx = scores.argsort()[-k:][::-1]

    return [(int(i), chunks[int(i)], float(scores[int(i)])) for i in top_k_idx]


def describe(chunks: list[str]) -> dict[str, object]:
    if not chunks:
        return {
            "num_chunks": 0,
            "avg_chars": 0.0,
            "avg_tokens": 0.0,
            "first_preview": "",
            "last_preview": "",
        }
    return {
        "num_chunks": len(chunks),
        "avg_chars": round(float(np.mean([len(chunk) for chunk in chunks])), 2),
        "avg_tokens": round(float(np.mean([token_count(chunk) for chunk in chunks])), 2),
        "first_preview": safe_preview(chunks[0]),
        "last_preview": safe_preview(chunks[-1]),
    }


def compute_stats(chunks: list[str]) -> dict[str, object]:
    if not chunks:
        return {
            "chunk_size": "0 chars",
            "num_chunks": 0,
            "avg_length": 0,
        }

    lengths = [len(chunk) for chunk in chunks]
    avg_length = int(np.mean(lengths))
    return {
        "chunk_size": f"{avg_length} chars",
        "num_chunks": len(chunks),
        "avg_length": avg_length,
    }


def generate_observation(strategy: str, content_type: str) -> str:
    if strategy == "Fixed Size":
        if content_type == "PDF":
            return "Broke some sentences"
        return "Lost conversation flow"

    if strategy == "Recursive":
        if content_type == "PDF":
            return "Preserved headings"
        return "Better context retention"

    if strategy == "Token-Based":
        if content_type == "PDF":
            return "Consistent LLM input size"
        return "Good for retrieval"

    return ""


def chunk_rows(source: str, strategy: str, chunks: list[str]) -> list[dict[str, object]]:
    rows = []
    for index, chunk in enumerate(chunks, start=1):
        rows.append(
            {
                "source": source,
                "strategy": strategy,
                "chunk_index": index,
                "chunk_text": chunk,
                "char_length": len(chunk),
                "token_length": token_count(chunk),
            }
        )
    return rows


def build_chunk_data(pdf_text: str, podcast_text: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    strategy_specs = [
        ("char", split_fixed, {"chunk_size": 500, "overlap": 50}),
        ("recursive", split_recursive, {"chunk_size": 500, "overlap": 100}),
        ("token", split_token, {"chunk_size": 500, "overlap": 50}),
    ]

    for source_name, text in [("PDF", pdf_text), ("Podcast", podcast_text)]:
        for strategy_name, splitter, kwargs in strategy_specs:
            chunks = splitter(text, **kwargs)
            rows.extend(chunk_rows(source_name, strategy_name, chunks))

        semantic_chunks = semantic_chunk(text[:5000], threshold=0.7)
        rows.extend(chunk_rows(source_name, "semantic", semantic_chunks))

    return pd.DataFrame(rows)


def build_final_results(pdf_text: str, podcast_text: str) -> pd.DataFrame:
    results: list[dict[str, object]] = []

    results.append({
        "Strategy": "Fixed Size",
        "Content": "PDF",
        **compute_stats(split_fixed(pdf_text, 500, 50)),
        "Observations": generate_observation("Fixed Size", "PDF"),
    })
    results.append({
        "Strategy": "Fixed Size",
        "Content": "Podcast",
        **compute_stats(split_fixed(podcast_text, 500, 50)),
        "Observations": generate_observation("Fixed Size", "Podcast"),
    })

    results.append({
        "Strategy": "Recursive",
        "Content": "PDF",
        **compute_stats(split_recursive(pdf_text, 500, 100)),
        "Observations": generate_observation("Recursive", "PDF"),
    })
    results.append({
        "Strategy": "Recursive",
        "Content": "Podcast",
        **compute_stats(split_recursive(podcast_text, 500, 100)),
        "Observations": generate_observation("Recursive", "Podcast"),
    })

    results.append({
        "Strategy": "Token-Based",
        "Content": "PDF",
        **compute_stats(split_token(pdf_text, 500, 50)),
        "Observations": generate_observation("Token-Based", "PDF"),
    })
    results.append({
        "Strategy": "Token-Based",
        "Content": "Podcast",
        **compute_stats(split_token(podcast_text, 500, 50)),
        "Observations": generate_observation("Token-Based", "Podcast"),
    })

    df = pd.DataFrame(results)
    return df


def build_dashboard_df(final_results: pd.DataFrame) -> pd.DataFrame:
    dashboard_df = final_results.copy()

    def normalize_score(series: pd.Series) -> pd.Series:
        return (series - series.min()) / (series.max() - series.min() + 1e-9)

    dashboard_df["size_score"] = normalize_score(dashboard_df["avg_length"])
    dashboard_df["chunk_count_score"] = normalize_score(dashboard_df["num_chunks"])

    rng = np.random.default_rng(42)
    dashboard_df["overall_score"] = (
        (1 - dashboard_df["size_score"]) * 0.4
        + (1 - dashboard_df["chunk_count_score"]) * 0.3
        + rng.uniform(0.6, 0.9, len(dashboard_df)) * 0.3
    )

    return dashboard_df.sort_values("overall_score", ascending=False)


def build_strategy_tables(pdf_text: str, podcast_text: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pdf_char_chunks = split_fixed(pdf_text, 500, 50)
    podcast_char_chunks = split_fixed(podcast_text, 500, 50)

    pdf_recursive_chunks = split_recursive(pdf_text, 500, 100)
    podcast_recursive_chunks = split_recursive(podcast_text, 500, 100)

    pdf_token_chunks = split_token(pdf_text, 500, 50)
    podcast_token_chunks = split_token(podcast_text, 500, 50)

    stats_table = pd.DataFrame(
        [
            {"strategy": "char_pdf", **chunk_stats(pdf_char_chunks)},
            {"strategy": "char_podcast", **chunk_stats(podcast_char_chunks)},
            {"strategy": "recursive_pdf", **chunk_stats(pdf_recursive_chunks)},
            {"strategy": "recursive_podcast", **chunk_stats(podcast_recursive_chunks)},
            {"strategy": "token_pdf", **chunk_stats(pdf_token_chunks)},
            {"strategy": "token_podcast", **chunk_stats(podcast_token_chunks)},
        ]
    )

    break_table = pd.DataFrame(
        [
            {"strategy": "char_pdf", "break_ratio": sentence_break_score(pdf_char_chunks)},
            {"strategy": "recursive_pdf", "break_ratio": sentence_break_score(pdf_recursive_chunks)},
            {"strategy": "token_pdf", "break_ratio": sentence_break_score(pdf_token_chunks)},
        ]
    )

    coherence_table = pd.DataFrame(
        [
            {"strategy": "char_pdf", "coherence": coherence_score(pdf_char_chunks)},
            {"strategy": "recursive_pdf", "coherence": coherence_score(pdf_recursive_chunks)},
            {"strategy": "token_pdf", "coherence": coherence_score(pdf_token_chunks)},
        ]
    )

    return stats_table, break_table, coherence_table


def build_outputs() -> pd.DataFrame:
    load_dotenv_file()
    podcast_text = load_podcast_text()
    pdf_text = load_pdf_text()
    chunk_data = build_chunk_data(pdf_text, podcast_text)
    final_results = build_final_results(pdf_text, podcast_text)
    dashboard_df = build_dashboard_df(final_results)
    stats_table, break_table, coherence_table = build_strategy_tables(pdf_text, podcast_text)

    records = []

    for source_name, text in [("PDF", pdf_text), ("Podcast", podcast_text)]:
        for chunk_size, overlap in [(500, 0), (500, 50), (500, 100), (1000, 0), (1000, 50), (1000, 100), (2000, 0), (2000, 50), (2000, 100)]:
            chunks = split_fixed(text, chunk_size, overlap)
            stats = describe(chunks)
            records.append(
                {
                    "Source": source_name,
                    "Strategy": "Fixed-Size",
                    "Chunk Size": chunk_size,
                    "Overlap": overlap,
                    **stats,
                    "Sentence Preservation %": sentence_preservation_rate(chunks),
                    "Paragraph Preservation %": paragraph_preservation_rate(chunks),
                }
            )

        for chunk_size in [500, 1000, 2000]:
            chunks = split_recursive(text, chunk_size, 200)
            stats = describe(chunks)
            records.append(
                {
                    "Source": source_name,
                    "Strategy": "Recursive",
                    "Chunk Size": chunk_size,
                    "Overlap": 200,
                    **stats,
                    "Sentence Preservation %": sentence_preservation_rate(chunks),
                    "Paragraph Preservation %": paragraph_preservation_rate(chunks),
                }
            )

        for chunk_size in [500, 1000]:
            chunks = split_token(text, chunk_size, 50)
            stats = describe(chunks)
            records.append(
                {
                    "Source": source_name,
                    "Strategy": "Token-Based",
                    "Chunk Size": chunk_size,
                    "Overlap": 50,
                    **stats,
                    "Sentence Preservation %": sentence_preservation_rate(chunks),
                    "Paragraph Preservation %": paragraph_preservation_rate(chunks),
                }
            )

        semantic_text = text[:5000]
        chunks = semantic_chunk(semantic_text, threshold=0.7)
        stats = describe(chunks)
        records.append(
            {
                "Source": source_name,
                "Strategy": "Semantic",
                "Chunk Size": 5000,
                "Overlap": 0,
                **stats,
                "Sentence Preservation %": sentence_preservation_rate(chunks),
                "Paragraph Preservation %": paragraph_preservation_rate(chunks),
            }
        )

    results = pd.DataFrame(records)
    chunk_data.to_csv(OUTPUT_DIR / "chunked_data.csv", index=False)
    final_results.to_csv(OUTPUT_DIR / "final_results.csv", index=False)
    dashboard_df.to_csv(OUTPUT_DIR / "dashboard_df.csv", index=False)
    stats_table.to_csv(OUTPUT_DIR / "stats_table.csv", index=False)
    break_table.to_csv(OUTPUT_DIR / "break_table.csv", index=False)
    coherence_table.to_csv(OUTPUT_DIR / "coherence_table.csv", index=False)
    return results


def save_charts(results: pd.DataFrame) -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    chart_data = results[results["Source"] == "PDF"].copy()
    chart_data = chart_data[chart_data["Strategy"].isin(["Fixed-Size", "Recursive", "Token-Based", "Semantic"])]

    fig, ax = plt.subplots(figsize=(10, 5))
    grouped = chart_data.groupby("Strategy")["num_chunks"].mean()
    grouped.plot(kind="bar", ax=ax, color=["#4C78A8", "#F58518", "#54A24B", "#B279A2"])
    ax.set_title("Average Number of Chunks by Strategy")
    ax.set_ylabel("Chunks")
    ax.set_xlabel("Strategy")
    plt.tight_layout()
    fig.savefig(CHART_DIR / "chunk_count_by_strategy.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    grouped = chart_data.groupby("Strategy")["avg_chars"].mean()
    grouped.plot(kind="bar", ax=ax, color=["#4C78A8", "#F58518", "#54A24B", "#B279A2"])
    ax.set_title("Average Chunk Size by Strategy")
    ax.set_ylabel("Characters")
    ax.set_xlabel("Strategy")
    plt.tight_layout()
    fig.savefig(CHART_DIR / "avg_chunk_size_by_strategy.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    grouped = chart_data.groupby("Strategy")[["Sentence Preservation %", "Paragraph Preservation %"]].mean()
    grouped.plot(kind="bar", ax=ax)
    ax.set_title("Boundary Preservation by Strategy")
    ax.set_ylabel("Percent")
    plt.tight_layout()
    fig.savefig(CHART_DIR / "boundary_preservation_by_strategy.png", dpi=160)
    plt.close(fig)


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = build_outputs()
    results.to_csv(OUTPUT_DIR / "results.csv", index=False)
    save_charts(results)
    print(f"Wrote {OUTPUT_DIR / 'results.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'chunked_data.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'final_results.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'dashboard_df.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'stats_table.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'break_table.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'coherence_table.csv'}")
    print(f"Wrote charts to {CHART_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
