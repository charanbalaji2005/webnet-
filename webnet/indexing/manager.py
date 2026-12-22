"""IndexManager: keeps the document store, lexical index and vector index in sync.

Incremental: re-indexing a document with unchanged content is a no-op; changed content
replaces its chunks in every index; deletion removes them everywhere.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from ..retrieval.chunking import chunk_text
from ..retrieval.dense import DenseIndex
from ..textutils import normalize_text
from ..utils import logger, read_json, write_json
from .lexical import open_lexical_index
from .store import DocumentStore


class IndexManager:
    def __init__(
        self,
        root: str | Path,
        embedder=None,
        trust_estimator=None,
        dense_kind: str = "flat",
        chunk_words: int = 160,
        chunk_overlap: int = 40,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.trust = trust_estimator
        self.store = DocumentStore(self.root / "documents.sqlite")
        self.lexical = open_lexical_index(self.root / "lexical")
        self.chunk_words, self.chunk_overlap = chunk_words, chunk_overlap
        meta_path = self.root / "index_meta.json"
        self.meta = read_json(meta_path) if meta_path.exists() else {}
        self.dense: DenseIndex | None = None
        if (self.root / "dense" / "dense_meta.json").exists():
            self.dense = DenseIndex.load(self.root / "dense")
        elif embedder is not None:
            self.dense = DenseIndex(embedder.model.config.embedding_dim, kind=dense_kind)
        self.dense_kind = dense_kind

    def add_documents(self, docs: Iterable[dict], batch_size: int = 64) -> dict:
        """docs: dicts with id (or url), text, optional title/url/published."""
        added = updated = skipped = chunks_total = 0
        pending: list[tuple[int, str, str]] = []  # (chunk_id, title, text)

        def flush() -> None:
            nonlocal pending
            if not pending:
                return
            if self.embedder is not None and self.dense is not None:
                vecs = self.embedder.encode_documents(
                    [t for _, _, t in pending], titles=[ti for _, ti, _ in pending], batch_size=batch_size, use_cache=False
                )
                self.dense.add(vecs, np.asarray([c for c, _, _ in pending], dtype=np.int64))
            pending = []

        for d in docs:
            text = d.get("text") or ""
            if not text.strip():
                continue
            ext_id = str(d.get("id") or d.get("url"))
            h = hashlib.sha1(normalize_text(text).encode("utf-8"), usedforsecurity=False).hexdigest()
            row = self.store.get_by_ext_id(ext_id)
            if row is not None and row["content_hash"] == h:
                skipped += 1
                continue
            if row is not None:
                old = self.store.chunk_ids_for_doc(row["doc_id"])
                self.lexical.delete(old)
                if self.dense is not None:
                    self.dense.delete(old)
                updated += 1
            else:
                added += 1
            trust = None
            if self.trust is not None:
                trust = self.trust.estimate(text[:5000], d.get("url"), d.get("title"), mc_samples=4).to_dict()
            doc_id = self.store.upsert_document(
                ext_id, d.get("url"), d.get("title"), text, d.get("published"), h, trust, d.get("meta")
            )
            chunks = chunk_text(text, self.chunk_words, self.chunk_overlap)
            ids = self.store.add_chunks(doc_id, [(c.index, c.char_start, c.char_end, c.text) for c in chunks])
            for cid, c in zip(ids, chunks):
                self.lexical.add(cid, d.get("title") or "", c.text)
                pending.append((cid, d.get("title") or "", c.text))
            chunks_total += len(chunks)
            if len(pending) >= 512:
                flush()
        flush()
        self.commit()
        res = {"added": added, "updated": updated, "skipped_unchanged": skipped, "chunks": chunks_total}
        logger.info("indexed %s", res)
        return res

    def delete_documents(self, ext_ids: list[str]) -> int:
        n = 0
        for e in ext_ids:
            ids = self.store.delete_document(e)
            if ids:
                self.lexical.delete(ids)
                if self.dense is not None:
                    self.dense.delete(ids)
                n += 1
        self.commit()
        return n

    def commit(self) -> None:
        self.store.commit()
        self.lexical.commit()
        if self.dense is not None:
            self.dense.save(self.root / "dense")
        self.meta.update(self.stats())
        write_json(self.root / "index_meta.json", self.meta)

    def stats(self) -> dict:
        size = sum(f.stat().st_size for f in self.root.rglob("*") if f.is_file())
        return {
            **self.store.stats(),
            "lexical_docs": len(self.lexical),
            "vectors": len(self.dense) if self.dense is not None else 0,
            "index_bytes": size,
        }
