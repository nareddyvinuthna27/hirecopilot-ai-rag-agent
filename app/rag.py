"""Lightweight Retrieval-Augmented Generation (RAG) retriever over HR documents."""

from dataclasses import dataclass
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KB_PATH = Path(__file__).resolve().parent.parent / "data" / "hr_knowledge_base.txt"


@dataclass
class RetrievedChunk:
    chunk_id: int
    title: str
    content: str
    similarity: float


def load_chunks(kb_path: Path = KB_PATH) -> list[tuple[str, str]]:
    """Split the knowledge base into clean section chunks."""
    if not kb_path.exists():
        return []
    raw_text = kb_path.read_text(encoding="utf-8").strip()
    raw_sections = [s.strip() for s in raw_text.split("\n\n") if s.strip()]
    chunks: list[tuple[str, str]] = []
    for section in raw_sections:
        lines = section.splitlines()
        title = lines[0].strip("[]") if lines else "HR Section"
        chunks.append((title, section))
    return chunks


def retrieve_top_chunks(
    query: str,
    top_k: int = 2,
    kb_path: Path = KB_PATH,
) -> list[RetrievedChunk]:
    """Rank HR knowledge chunks against a query using TF-IDF cosine similarity."""
    chunks = load_chunks(kb_path)
    if not chunks or not query.strip():
        return []

    corpus = [content for _, content in chunks]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(corpus + [query])
    doc_vectors = matrix[:-1]
    query_vector = matrix[-1]

    scores = cosine_similarity(query_vector, doc_vectors).flatten()
    ranked_indices = scores.argsort()[::-1][:top_k]

    results: list[RetrievedChunk] = []
    for idx in ranked_indices:
        title, content = chunks[int(idx)]
        results.append(
            RetrievedChunk(
                chunk_id=int(idx) + 1,
                title=title,
                content=content,
                similarity=round(float(scores[int(idx)]), 4),
            )
        )
    return results
