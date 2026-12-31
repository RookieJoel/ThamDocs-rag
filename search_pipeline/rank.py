"""Rank chunks for a question by meaning, by keyword, and by both. Rankings are lists of chunk indexes."""

import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass

import numpy as np

from search_pipeline.embed import Item, embedding_input

FUSION_K = 60  # the usual constant for reciprocal rank fusion


@dataclass(frozen=True)
class SearchableChunk:
    chunk_id: str
    source_file: str
    kind: str
    page_start: int
    page_end: int
    title: str
    section_path: str
    body: str
    image_path: str | None = None

    @property
    def pages(self) -> str:
        return f"p{self.page_start}" + (f"-{self.page_end}" if self.page_end != self.page_start else "")

    @property
    def model_input(self) -> Item:
        """What both models read: the title and section path on top of the body, and the picture of a figure."""
        return embedding_input(self.title, self.section_path, self.body), self.image_path


def searchable_chunks(db: sqlite3.Connection, settings: str) -> list[SearchableChunk]:
    query = (
        "SELECT chunk_id, source_name, kind, page_start, page_end, title, section_path, body, image_path "
        "FROM chunks JOIN documents USING (doc_id) WHERE settings = ? AND part != 'references' "
        "ORDER BY source_name, first_position, chunk_id"
    )
    return [SearchableChunk(*row) for row in db.execute(query, (settings,))]


def load_vectors(db: sqlite3.Connection, chunks: list[SearchableChunk], recipe: str) -> np.ndarray:
    stored = dict(db.execute("SELECT chunk_id, vector FROM embeddings WHERE recipe = ?", (recipe,)))
    if missing := sum(chunk.chunk_id not in stored for chunk in chunks):
        raise LookupError(f"{missing} chunks have no vector, run search_pipeline/embedding.py first")
    return np.stack([np.frombuffer(stored[chunk.chunk_id], dtype=np.float32) for chunk in chunks])


def rank_by_meaning(vectors: np.ndarray, question: np.ndarray) -> list[int]:
    cosine = vectors @ question / np.linalg.norm(vectors, axis=1)
    return np.argsort(-cosine, kind="stable").tolist()


def rank_by_keyword(chunks: list[SearchableChunk], question: str) -> list[int]:
    """BM25 from SQLite FTS5. Any shared word counts, and chunks that share none are left out."""
    words = re.findall(r"\w+", question)
    if not words:
        return []
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE pages USING fts5(title, section_path, body, tokenize='porter unicode61')")
        db.executemany("INSERT INTO pages VALUES (?, ?, ?)", [(c.title, c.section_path, c.body) for c in chunks])
        query = "SELECT rowid - 1 FROM pages WHERE pages MATCH ? ORDER BY rank, rowid"
        return [index for (index,) in db.execute(query, (" OR ".join(f'"{word}"' for word in words),))]


def fuse(rankings: list[list[int]]) -> list[int]:
    """Reciprocal rank fusion: a chunk scores 1 / (60 + rank) in each ranking it appears in."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            scores[index] += 1 / (FUSION_K + rank)
    return sorted(scores, key=lambda index: (-scores[index], index))
