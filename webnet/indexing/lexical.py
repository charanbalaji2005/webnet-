"""Persistent BM25 lexical index on Tantivy (Rust), with an in-memory fallback."""

from __future__ import annotations

import re
from pathlib import Path

from ..retrieval.bm25 import BM25Index

try:
    import tantivy  # type: ignore
except ImportError:  # pragma: no cover
    tantivy = None

_QUERY_CHARS = re.compile(r"[^\w\s]", re.UNICODE)


class TantivyIndex:
    def __init__(self, path: str | Path, heap_size: int = 128_000_000) -> None:
        if tantivy is None:
            raise ImportError("tantivy is not installed")
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        sb = tantivy.SchemaBuilder()
        sb.add_text_field("title", stored=False)
        sb.add_text_field("body", stored=False)
        sb.add_integer_field("chunk_id", stored=True, indexed=True, fast=True)
        self.schema = sb.build()
        exists = (self.path / "meta.json").exists()
        self.index = tantivy.Index.open(str(self.path)) if exists else tantivy.Index(self.schema, path=str(self.path))
        self.heap_size = heap_size
        self._writer = None

    @property
    def writer(self):
        if self._writer is None:
            self._writer = self.index.writer(heap_size=self.heap_size)
        return self._writer

    def add(self, chunk_id: int, title: str, body: str) -> None:
        self.writer.add_document(tantivy.Document(chunk_id=int(chunk_id), title=title or "", body=body))

    def delete(self, chunk_ids: list[int]) -> None:
        for cid in chunk_ids:
            self.writer.delete_documents_by_query(tantivy.Query.term_query(self.schema, "chunk_id", int(cid)))

    def commit(self) -> None:
        if self._writer is not None:
            self._writer.commit()
            self._writer.wait_merging_threads()
            self._writer = None
        self.index.reload()

    def __len__(self) -> int:
        return self.index.searcher().num_docs

    def search(self, query: str, top_k: int = 100) -> list[tuple[int, float]]:
        cleaned = _QUERY_CHARS.sub(" ", query).strip()
        if not cleaned:
            return []
        terms = " ".join(t for t in cleaned.split() if t.upper() not in ("AND", "OR", "NOT"))
        try:
            q = self.index.parse_query(terms, ["title", "body"])
        except ValueError:
            return []
        searcher = self.index.searcher()
        res = searcher.search(q, top_k)
        return [(int(searcher.doc(addr)["chunk_id"][0]), float(score)) for score, addr in res.hits]


class MemoryLexicalIndex:
    """Fallback when Tantivy is unavailable: rebuilds an in-memory BM25 on commit."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.docs: dict[int, str] = {}
        self.path = Path(path) if path else None
        self._bm25: BM25Index | None = None
        if self.path and (self.path / "bm25.pkl").exists():
            self._bm25 = BM25Index.load(self.path / "bm25.pkl")
            self.docs = {int(i): "" for i in self._bm25.doc_ids}

    def add(self, chunk_id: int, title: str, body: str) -> None:
        self.docs[int(chunk_id)] = f"{title} {body}"

    def delete(self, chunk_ids: list[int]) -> None:
        for c in chunk_ids:
            self.docs.pop(int(c), None)

    def commit(self) -> None:
        ids = list(self.docs)
        self._bm25 = BM25Index().fit([self.docs[i] for i in ids], [str(i) for i in ids])
        if self.path:
            self.path.mkdir(parents=True, exist_ok=True)
            self._bm25.save(self.path / "bm25.pkl")

    def __len__(self) -> int:
        return len(self.docs)

    def search(self, query: str, top_k: int = 100) -> list[tuple[int, float]]:
        if self._bm25 is None:
            return []
        return [(int(self._bm25.doc_ids[i]), s) for i, s in self._bm25.search(query, top_k)]


def open_lexical_index(path: str | Path):
    return TantivyIndex(path) if tantivy is not None else MemoryLexicalIndex(path)
