"""BM25 lexical retrieval.

Two backends:
  * ``BM25Index`` — in-memory sparse-matrix BM25 (scipy), fast for up to a few million
    passages; used for hard-negative mining and evaluation.
  * ``TantivyIndex`` (in ``webnet.indexing.lexical``) — persistent on-disk index for the
    search engine, using the Rust Tantivy engine.
"""

from __future__ import annotations

import pickle
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

from ..textutils import STOPWORDS

_TOKEN = re.compile(r"\w+", re.UNICODE)


def light_stem(w: str) -> str:
    for suf in ("ingly", "edly", "ing", "ies", "ied", "ed", "es", "s", "ly"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf in ("ies", "ied") else "")
    return w


def bm25_tokenize(text: str) -> list[str]:
    return [light_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, k1: float = 0.9, b: float = 0.4) -> None:
        self.k1, self.b = k1, b
        self.vocab: dict[str, int] = {}
        self.matrix: sparse.csc_matrix | None = None
        self.idf: np.ndarray | None = None
        self.doc_ids: list[str] = []

    def fit(self, docs: list[str], doc_ids: list[str] | None = None) -> BM25Index:
        rows, cols, vals = [], [], []
        lengths = np.zeros(len(docs), dtype=np.float32)
        for i, d in enumerate(docs):
            c = Counter(bm25_tokenize(d))
            lengths[i] = sum(c.values())
            for t, n in c.items():
                j = self.vocab.setdefault(t, len(self.vocab))
                rows.append(i)
                cols.append(j)
                vals.append(n)
        tf = sparse.csr_matrix((np.asarray(vals, np.float32), (rows, cols)), shape=(len(docs), len(self.vocab)))
        df = np.bincount(tf.indices, minlength=len(self.vocab)).astype(np.float32)
        n = len(docs)
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        avgdl = max(float(lengths.mean()) if n else 1.0, 1e-6)
        denom_doc = self.k1 * (1 - self.b + self.b * lengths / avgdl)
        tf = tf.tocoo()
        w = tf.data * (self.k1 + 1) / (tf.data + denom_doc[tf.row])
        self.matrix = sparse.csc_matrix((w.astype(np.float32), (tf.row, tf.col)), shape=tf.shape)
        self.doc_ids = list(doc_ids) if doc_ids is not None else [str(i) for i in range(n)]
        return self

    def __len__(self) -> int:
        return len(self.doc_ids)

    def score(self, query: str) -> np.ndarray:
        assert self.matrix is not None, "index not fitted"
        terms = [self.vocab[t] for t in bm25_tokenize(query) if t in self.vocab]
        if not terms:
            return np.zeros(self.matrix.shape[0], dtype=np.float32)
        c = Counter(terms)
        cols = list(c)
        q = np.asarray([self.idf[j] * c[j] for j in cols], dtype=np.float32)
        return np.asarray(self.matrix[:, cols] @ q).ravel()

    def search(self, query: str, top_k: int = 100) -> list[tuple[int, float]]:
        s = self.score(query)
        k = min(top_k, len(s))
        if k == 0:
            return []
        idx = np.argpartition(-s, k - 1)[:k]
        idx = idx[np.argsort(-s[idx])]
        return [(int(i), float(s[i])) for i in idx if s[i] > 0]

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "k1": self.k1,
                    "b": self.b,
                    "vocab": self.vocab,
                    "matrix": self.matrix,
                    "idf": self.idf,
                    "doc_ids": self.doc_ids,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

    @classmethod
    def load(cls, path: str | Path) -> BM25Index:
        # Only load index files that this library wrote (pickle executes code on load).
        with open(path, "rb") as f:
            st = pickle.load(f)
        idx = cls(st["k1"], st["b"])
        idx.vocab, idx.matrix, idx.idf, idx.doc_ids = st["vocab"], st["matrix"], st["idf"], st["doc_ids"]
        return idx
