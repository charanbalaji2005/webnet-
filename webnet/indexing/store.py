"""SQLite document + chunk store (persistent, incremental, supports deletion)."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
    ext_id TEXT UNIQUE NOT NULL,
    url TEXT, title TEXT, text TEXT NOT NULL, published TEXT,
    content_hash TEXT NOT NULL, indexed_at REAL NOT NULL,
    trust_json TEXT, meta_json TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL, char_start INTEGER NOT NULL, char_end INTEGER NOT NULL, text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_docs_hash ON documents(content_hash);
"""


class DocumentStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def get_by_ext_id(self, ext_id: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM documents WHERE ext_id=?", (ext_id,)).fetchone()

    def has_hash(self, content_hash: str) -> bool:
        return self.conn.execute("SELECT 1 FROM documents WHERE content_hash=? LIMIT 1", (content_hash,)).fetchone() is not None

    def upsert_document(
        self,
        ext_id: str,
        url: str | None,
        title: str | None,
        text: str,
        published: str | None,
        content_hash: str,
        trust: dict | None = None,
        meta: dict | None = None,
    ) -> int:
        with self._lock:
            row = self.get_by_ext_id(ext_id)
            if row is not None:
                self.conn.execute("DELETE FROM chunks WHERE doc_id=?", (row["doc_id"],))
                self.conn.execute(
                    "UPDATE documents SET url=?, title=?, text=?, published=?, content_hash=?, indexed_at=?, trust_json=?, meta_json=? WHERE doc_id=?",
                    (
                        url,
                        title,
                        text,
                        published,
                        content_hash,
                        time.time(),
                        json.dumps(trust) if trust else None,
                        json.dumps(meta) if meta else None,
                        row["doc_id"],
                    ),
                )
                return int(row["doc_id"])
            cur = self.conn.execute(
                "INSERT INTO documents (ext_id,url,title,text,published,content_hash,indexed_at,trust_json,meta_json) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    ext_id,
                    url,
                    title,
                    text,
                    published,
                    content_hash,
                    time.time(),
                    json.dumps(trust) if trust else None,
                    json.dumps(meta) if meta else None,
                ),
            )
            return int(cur.lastrowid)

    def add_chunks(self, doc_id: int, chunks: list[tuple[int, int, int, str]]) -> list[int]:
        with self._lock:
            ids = []
            for idx, s, e, text in chunks:
                cur = self.conn.execute(
                    "INSERT INTO chunks (doc_id,chunk_index,char_start,char_end,text) VALUES (?,?,?,?,?)",
                    (doc_id, idx, s, e, text),
                )
                ids.append(int(cur.lastrowid))
            return ids

    def chunk_ids_for_doc(self, doc_id: int) -> list[int]:
        return [r[0] for r in self.conn.execute("SELECT chunk_id FROM chunks WHERE doc_id=?", (doc_id,))]

    def delete_document(self, ext_id: str) -> list[int]:
        with self._lock:
            row = self.get_by_ext_id(ext_id)
            if row is None:
                return []
            ids = self.chunk_ids_for_doc(row["doc_id"])
            self.conn.execute("DELETE FROM chunks WHERE doc_id=?", (row["doc_id"],))
            self.conn.execute("DELETE FROM documents WHERE doc_id=?", (row["doc_id"],))
            self.conn.commit()
            return ids

    def get_chunks(self, chunk_ids: list[int]) -> dict[int, dict]:
        if not chunk_ids:
            return {}
        q = ",".join("?" * len(chunk_ids))
        # only "?" placeholders are interpolated; values are bound parameters
        rows = self.conn.execute(  # noqa: S608
            f"SELECT c.chunk_id, c.chunk_index, c.char_start, c.char_end, c.text AS chunk_text, d.doc_id, d.ext_id, d.url, "
            f"d.title, d.published, d.trust_json, d.text AS doc_text FROM chunks c JOIN documents d ON c.doc_id=d.doc_id "
            f"WHERE c.chunk_id IN ({q})",
            list(chunk_ids),
        ).fetchall()
        out = {}
        for r in rows:
            d = dict(r)
            d["trust"] = json.loads(d.pop("trust_json")) if d.get("trust_json") else None
            out[int(r["chunk_id"])] = d
        return out

    def stats(self) -> dict:
        nd = self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        nc = self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"documents": nd, "chunks": nc, "bytes": self.path.stat().st_size if self.path.exists() else 0}

    def commit(self) -> None:
        with self._lock:
            self.conn.commit()

    def close(self) -> None:
        self.conn.close()
