"""Read ready elements and keep chunks, in the same SQLite file as the parsed documents."""

import json
import sqlite3
from dataclasses import astuple, fields
from pathlib import Path

from chunking_pipeline.models import Chunk, SourceElement
from data_ingestion_pipeline.models import ElementKind

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id       TEXT PRIMARY KEY,  -- hash of the content and settings
    doc_id         TEXT NOT NULL REFERENCES documents ON DELETE CASCADE,
    settings       TEXT NOT NULL,  -- size and overlap in words, such as '400w-50o'
    kind           TEXT NOT NULL CHECK (kind IN ('text', 'table', 'figure')),
    part           TEXT NOT NULL CHECK (part IN ('main', 'references', 'appendix')),
    title          TEXT NOT NULL,
    section_path   TEXT NOT NULL,
    page_start     INTEGER NOT NULL,
    page_end       INTEGER NOT NULL,
    first_position INTEGER NOT NULL,
    last_position  INTEGER NOT NULL,
    body           TEXT NOT NULL,  -- without the title and section path
    image_path     TEXT  -- relative to the store folder
);
CREATE INDEX IF NOT EXISTS chunks_by_document ON chunks (doc_id, settings);
CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id TEXT NOT NULL REFERENCES chunks ON DELETE CASCADE,
    recipe   TEXT NOT NULL,  -- the model, and what was put on top of the body
    vector   BLOB NOT NULL,  -- float32
    PRIMARY KEY (chunk_id, recipe)
);
"""
COLUMNS = [field.name for field in fields(Chunk)]


class ChunkStore:
    def __init__(self, root: Path):
        self.db = sqlite3.connect(root / "ingestion.db", timeout=60)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def documents(self) -> list[tuple[str, str]]:
        query = "SELECT doc_id, source_name FROM documents WHERE status = 'stored' ORDER BY source_name, doc_id"
        return self.db.execute(query).fetchall()

    def elements(self, doc_id: str) -> list[SourceElement]:
        query = (
            "SELECT position, page_no, kind, section, content, cells, image_path "
            "FROM ready_elements WHERE doc_id = ? ORDER BY position"
        )
        return [
            SourceElement(
                position,
                page_no,
                ElementKind(kind),
                section,
                content,
                tuple(tuple(row) for row in json.loads(cells)) if cells else None,
                image_path,
            )
            for position, page_no, kind, section, content, cells, image_path in self.db.execute(query, (doc_id,))
        ]

    def save(self, doc_id: str, settings: str, chunks: list[Chunk]) -> tuple[int, int]:
        """Make the stored chunks match these, and return how many were added and deleted.

        Unchanged chunks are updated in place, never deleted, because that would take their embeddings along.
        """
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            query = "SELECT chunk_id FROM chunks WHERE doc_id = ? AND settings = ?"
            old = {chunk_id for (chunk_id,) in self.db.execute(query, (doc_id, settings))}
            new = {chunk.chunk_id for chunk in chunks}
            self.db.executemany("DELETE FROM chunks WHERE chunk_id = ?", [(chunk_id,) for chunk_id in old - new])
            self.db.executemany(
                f"INSERT INTO chunks ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))}) "
                f"ON CONFLICT (chunk_id) DO UPDATE SET {', '.join(f'{c} = excluded.{c}' for c in COLUMNS[1:])}",
                [astuple(chunk) for chunk in chunks],
            )
        return len(new - old), len(old - new)
