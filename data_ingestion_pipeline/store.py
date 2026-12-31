"""Keep parsed documents in SQLite, with figure images as files beside the database.

A document's rows and images appear together or not at all. Its images go into a folder of their own,
which counts for nothing until the rows that point to it are committed.
"""

import json
import shutil
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from data_ingestion_pipeline.models import PageCheck, ParsedDocument

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id           TEXT PRIMARY KEY,  -- sha256 of the file's bytes
    source_name      TEXT NOT NULL,
    status           TEXT NOT NULL CHECK (status IN ('stored', 'failed')),
    error            TEXT,  -- why the last attempt failed; if status is 'stored', an older version is in use
    pipeline_version TEXT NOT NULL,
    ingested_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pages (
    doc_id  TEXT NOT NULL REFERENCES documents ON DELETE CASCADE,
    page_no INTEGER NOT NULL,
    status  TEXT NOT NULL CHECK (status IN ('ok', 'quarantined')),
    reasons TEXT NOT NULL,  -- JSON list
    PRIMARY KEY (doc_id, page_no)
);
CREATE TABLE IF NOT EXISTS elements (
    doc_id     TEXT NOT NULL,
    position   INTEGER NOT NULL,  -- reading order within the document
    page_no    INTEGER NOT NULL,
    kind       TEXT NOT NULL CHECK (kind IN ('text', 'table', 'figure')),
    section    TEXT NOT NULL,
    content    TEXT NOT NULL,  -- the text, or the caption of a table or figure
    cells      TEXT,  -- JSON rows of a table
    image_path TEXT,  -- relative to the store folder
    PRIMARY KEY (doc_id, position),
    FOREIGN KEY (doc_id, page_no) REFERENCES pages ON DELETE CASCADE
);
-- Later stages read this view, never the elements table, so they cannot pick up a quarantined page.
CREATE VIEW IF NOT EXISTS ready_elements AS
    SELECT documents.source_name, elements.*
    FROM elements JOIN pages USING (doc_id, page_no) JOIN documents USING (doc_id)
    WHERE pages.status = 'ok';
"""


class Store:
    def __init__(self, root: Path):
        self.root = root
        self.assets = root / "assets"
        self.assets.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(root / "ingestion.db", timeout=60)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def is_stored(self, doc_id: str, version: str) -> bool:
        query = "SELECT 1 FROM documents WHERE doc_id = ? AND pipeline_version = ? AND status = 'stored'"
        return self.db.execute(query, (doc_id, version)).fetchone() is not None

    def save(
        self, doc_id: str, source_name: str, version: str, document: ParsedDocument, pages: list[PageCheck]
    ) -> None:
        """Store a document, replacing the output of an older version."""
        folder = self.assets / doc_id / version
        partial = folder.with_name(f"{version}.partial")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")  # keeps a second run from deleting the images below
            if self.is_stored(doc_id, version):  # a second run got here first
                return
            partial.mkdir(parents=True)
            image_paths = {}
            for element in document.elements:
                if element.image:
                    name = f"{element.position:04d}.png"
                    (partial / name).write_bytes(element.image)
                    image_paths[element.position] = (folder / name).relative_to(self.root).as_posix()
            partial.rename(folder)

            self.db.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))  # takes its pages and elements too
            self.db.execute(
                "INSERT INTO documents VALUES (?, ?, 'stored', NULL, ?, ?)", (doc_id, source_name, version, now())
            )
            self.db.executemany(
                "INSERT INTO pages VALUES (?, ?, ?, ?)",
                [(doc_id, page.page_no, page.status, to_json(page.reasons)) for page in pages],
            )
            self.db.executemany(
                "INSERT INTO elements VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        doc_id,
                        element.position,
                        element.page_no,
                        element.kind,
                        element.section,
                        element.content,
                        to_json(element.cells) if element.cells is not None else None,
                        image_paths.get(element.position),
                    )
                    for element in document.elements
                ],
            )

    def record_failure(self, doc_id: str, source_name: str, version: str, error: str) -> None:
        """Remember why a document failed. If an older version is stored, it stays in use."""
        with self.db:
            self.db.execute("DELETE FROM documents WHERE doc_id = ? AND status = 'failed'", (doc_id,))
            self.db.execute(
                "INSERT INTO documents VALUES (?, ?, 'failed', ?, ?, ?) "
                "ON CONFLICT (doc_id) DO UPDATE SET error = excluded.error",
                (doc_id, source_name, error, version, now()),
            )

    def remove_unused_images(self) -> None:
        """Delete image folders that no stored document points to, left by a crash or an older version."""
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")  # waits for a second run that is saving images right now
            stored = self.db.execute("SELECT doc_id, pipeline_version FROM documents WHERE status = 'stored'")
            in_use = {self.assets / doc_id / version for doc_id, version in stored}
            for folder in list(self.assets.glob("*/*")):
                if folder.is_dir() and folder not in in_use:
                    shutil.rmtree(folder)

    def quarantined_pages(self) -> list[tuple[str, int, list[str]]]:
        query = (
            "SELECT source_name, page_no, reasons FROM pages JOIN documents USING (doc_id) "
            "WHERE pages.status = 'quarantined' ORDER BY source_name, page_no"
        )
        return [(name, page_no, json.loads(reasons)) for name, page_no, reasons in self.db.execute(query)]


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def to_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)
