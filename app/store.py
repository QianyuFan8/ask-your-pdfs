"""Persistence (SQLite) and the in-memory search indexes built from it.

SQLite is the source of truth: one transaction writes a document and all of its chunks and
embeddings, so an interrupted ingestion can never leave chunks without vectors. On startup the
numpy matrix and the BM25 inverted index are rebuilt from the database. SQLite's own full-text
search (FTS5) is deliberately not used: keyword search is our own BM25.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.ingestion.chunker import Chunk
from app.retrieval.bm25 import BM25Index
from app.retrieval.dense import DenseIndex

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,            -- sha256 of the file bytes
    filename TEXT NOT NULL,
    pages INTEGER NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    section TEXT NOT NULL,
    page_start INTEGER NOT NULL,
    page_end INTEGER NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
"""


@dataclass(frozen=True)
class ChunkRecord:
    id: int
    doc_id: str
    filename: str
    section: str
    page_start: int
    page_end: int
    kind: str
    text: str

    @property
    def pages(self) -> str:
        if self.page_start == self.page_end:
            return str(self.page_start)
        return f"{self.page_start}-{self.page_end}"

    @property
    def title(self) -> str:
        return f"{self.filename} · {self.section or 'untitled section'} · p.{self.pages}"


def index_text(filename: str, section: str, text: str) -> str:
    """The text that is embedded and BM25-indexed: chunk plus its document/section context."""
    stem = filename.rsplit(".", 1)[0]
    return f"{stem} > {section}\n{text}" if section else f"{stem}\n{text}"


class KnowledgeBase:
    def __init__(self, data_dir: Path):
        data_dir.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(data_dir / "kb.sqlite3", check_same_thread=False)
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.executescript(SCHEMA)
        self._lock = threading.RLock()
        self.records: list[ChunkRecord] = []
        self.bm25 = BM25Index()
        self.dense = DenseIndex()
        self._load()

    # ---- persistence -------------------------------------------------------------------
    def _load(self) -> None:
        rows = self._db.execute(
            "SELECT c.id, c.doc_id, d.filename, c.section, c.page_start, c.page_end, c.kind,"
            " c.text, c.embedding FROM chunks c JOIN documents d ON d.id = c.doc_id"
            " ORDER BY c.id"
        ).fetchall()
        if rows:
            vectors = np.vstack([np.frombuffer(r[8], dtype=np.float32) for r in rows])
            self._index([ChunkRecord(*r[:8]) for r in rows], vectors)

    def _index(self, records: list[ChunkRecord], vectors: np.ndarray) -> None:
        for r in records:
            self.bm25.add(index_text(r.filename, r.section, r.text))
        self.dense.add(vectors)
        self.records.extend(records)

    def has_document(self, doc_id: str) -> bool:
        return self._db.execute("SELECT 1 FROM documents WHERE id = ?", (doc_id,)).fetchone() \
            is not None

    def add_document(self, doc_id: str, filename: str, pages: int, chunks: list[Chunk],
                     vectors: np.ndarray) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and embeddings differ in length")
        vectors = np.asarray(vectors, dtype=np.float32)
        with self._lock:
            if self.has_document(doc_id):
                return 0
            with self._db:  # one transaction: all or nothing
                self._db.execute(
                    "INSERT INTO documents (id, filename, pages, created_at) VALUES (?, ?, ?, ?)",
                    (doc_id, filename, pages, time.time()),
                )
                ids = []
                for seq, (c, v) in enumerate(zip(chunks, vectors, strict=True)):
                    cur = self._db.execute(
                        "INSERT INTO chunks (doc_id, seq, section, page_start, page_end, kind,"
                        " text, embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (doc_id, seq, c.section, c.page_start, c.page_end, c.kind, c.text,
                         v.tobytes()),
                    )
                    ids.append(cur.lastrowid)
            records = [
                ChunkRecord(i, doc_id, filename, c.section, c.page_start, c.page_end, c.kind,
                            c.text)
                for i, c in zip(ids, chunks, strict=True)
            ]
            self._index(records, vectors)
            return len(records)

    def delete_document(self, doc_id: str) -> bool:
        """Remove a document and its chunks, then rebuild the in-memory indexes from SQLite.

        The rebuilt indexes are new objects swapped in under the lock, so a query that took a
        snapshot before the delete keeps searching the indexes it started with.
        """
        with self._lock:
            if not self.has_document(doc_id):
                return False
            with self._db:
                self._db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))  # cascades
            self.records, self.bm25, self.dense = [], BM25Index(), DenseIndex()
            self._load()
            return True

    def documents(self) -> list[dict]:
        rows = self._db.execute(
            "SELECT d.id, d.filename, d.pages, d.created_at, COUNT(c.id),"
            " SUM(c.kind = 'table') FROM documents d LEFT JOIN chunks c ON c.doc_id = d.id"
            " GROUP BY d.id ORDER BY d.created_at"
        ).fetchall()
        return [
            {"id": r[0], "filename": r[1], "pages": r[2], "chunks": r[4], "tables": r[5] or 0}
            for r in rows
        ]

    # ---- search ------------------------------------------------------------------------
    def snapshot(self):
        """Consistent view for one query: records, vectors and the BM25 index they belong to.

        Ingestion only appends, so the first n entries stay valid; a delete swaps in new index
        objects, so the BM25 index returned here still matches these records.
        """
        with self._lock:
            n = len(self.records)
            return self.records[:n], self.dense.matrix[:n], self.bm25

    def bm25_search(self, query: str, top_n: int, limit: int,
                    index: BM25Index | None = None) -> list[tuple[int, float]]:
        with self._lock:
            hits = (index or self.bm25).search(query, top_n)
            return [(i, s) for i, s in hits if i < limit]
