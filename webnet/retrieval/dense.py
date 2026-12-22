"""Dense vector indexes: FAISS (exact / IVF / HNSW) with an hnswlib alternative.

Vectors are L2-normalised, so inner product == cosine similarity. Indexes support
incremental addition, deletion by id and persistence (memory-mapped on load for FAISS
flat indexes).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..utils import read_json, write_json

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover - optional
    faiss = None
try:
    import hnswlib  # type: ignore
except ImportError:  # pragma: no cover - optional
    hnswlib = None


class DenseIndex:
    """Vector index keyed by integer ids (int64)."""

    def __init__(
        self,
        dim: int,
        kind: str = "flat",
        hnsw_m: int = 32,
        ef_construction: int = 200,
        ef_search: int = 128,
        max_elements: int = 1_000_000,
    ) -> None:
        self.dim, self.kind = dim, kind
        self.hnsw_m, self.ef_construction, self.ef_search = hnsw_m, ef_construction, ef_search
        self.max_elements = max_elements
        if kind in ("flat", "faiss-hnsw"):
            if faiss is None:
                raise ImportError("faiss-cpu is required for kind='flat'/'faiss-hnsw'")
            base = faiss.IndexFlatIP(dim) if kind == "flat" else faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
            if kind == "faiss-hnsw":
                base.hnsw.efConstruction = ef_construction
                base.hnsw.efSearch = ef_search
            self.index = faiss.IndexIDMap2(base)
            self._deleted: set[int] = set()
        elif kind == "hnswlib":
            if hnswlib is None:
                raise ImportError("hnswlib is required for kind='hnswlib'")
            self.index = hnswlib.Index(space="ip", dim=dim)
            self.index.init_index(
                max_elements=max_elements, ef_construction=ef_construction, M=hnsw_m, allow_replace_deleted=True
            )
            self.index.set_ef(ef_search)
            self._deleted = set()
        else:
            raise ValueError(f"unknown index kind {kind}")

    def __len__(self) -> int:
        n = self.index.ntotal if self.kind != "hnswlib" else self.index.get_current_count()
        return n - len(self._deleted)

    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        ids = np.asarray(ids, dtype=np.int64)
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vectors.shape[1]}")
        if self.kind == "hnswlib":
            need = self.index.get_current_count() + len(ids)
            if need > self.index.get_max_elements():
                self.index.resize_index(max(need, 2 * self.index.get_max_elements()))
            self.index.add_items(vectors, ids, replace_deleted=True)
        else:
            if self.kind == "flat":
                existing = [int(i) for i in ids if int(i) in self._ids_cache()]
                if existing:
                    self.index.remove_ids(np.asarray(existing, dtype=np.int64))
            self.index.add_with_ids(vectors, ids)
        self._deleted -= set(int(i) for i in ids)

    def _ids_cache(self) -> set[int]:
        if self.kind == "hnswlib":
            return set()
        return set(faiss.vector_to_array(self.index.id_map).tolist())

    def delete(self, ids: list[int]) -> None:
        if self.kind == "hnswlib":
            for i in ids:
                try:
                    self.index.mark_deleted(int(i))
                except RuntimeError:
                    pass
            self._deleted |= set(int(i) for i in ids)
        elif self.kind == "flat":
            self.index.remove_ids(np.asarray(ids, dtype=np.int64))
        else:  # HNSW graphs in FAISS cannot remove; filter at query time
            self._deleted |= set(int(i) for i in ids)

    def search(self, queries: np.ndarray, top_k: int = 100) -> tuple[np.ndarray, np.ndarray]:
        queries = np.ascontiguousarray(np.atleast_2d(queries), dtype=np.float32)
        n = len(self)
        if n == 0:
            return np.zeros((len(queries), 0), np.float32), np.zeros((len(queries), 0), np.int64)
        k = min(top_k + len(self._deleted), n + len(self._deleted))
        if self.kind == "hnswlib":
            labels, dist = self.index.knn_query(queries, k=min(k, self.index.get_current_count()))
            scores, ids = 1 - dist, labels.astype(np.int64)
        else:
            scores, ids = self.index.search(queries, k)
        if self._deleted:
            out_s, out_i = [], []
            for s_row, i_row in zip(scores, ids):
                keep = [(s, i) for s, i in zip(s_row, i_row) if i >= 0 and int(i) not in self._deleted][:top_k]
                out_s.append([s for s, _ in keep])
                out_i.append([i for _, i in keep])
            width = max((len(r) for r in out_i), default=0)
            scores = np.array([r + [-np.inf] * (width - len(r)) for r in out_s], np.float32)
            ids = np.array([r + [-1] * (width - len(r)) for r in out_i], np.int64)
        return scores[:, :top_k], ids[:, :top_k]

    def get_vectors(self, ids: list[int]) -> dict[int, np.ndarray]:
        """Stored vectors for the given ids (missing/deleted ids are omitted)."""
        out: dict[int, np.ndarray] = {}
        for i in ids:
            if int(i) in self._deleted:
                continue
            try:
                if self.kind == "hnswlib":
                    out[int(i)] = np.asarray(self.index.get_items([int(i)])[0], dtype=np.float32)
                else:
                    out[int(i)] = self.index.reconstruct(int(i))
            except (RuntimeError, KeyError):
                continue
        return out

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        if self.kind == "hnswlib":
            self.index.save_index(str(p / "vectors.hnsw"))
        else:
            faiss.write_index(self.index, str(p / "vectors.faiss"))
        write_json(
            p / "dense_meta.json",
            {
                "dim": self.dim,
                "kind": self.kind,
                "hnsw_m": self.hnsw_m,
                "ef_construction": self.ef_construction,
                "ef_search": self.ef_search,
                "max_elements": self.max_elements,
                "deleted": sorted(self._deleted),
            },
        )

    @classmethod
    def load(cls, path: str | Path, mmap: bool = True) -> DenseIndex:
        p = Path(path)
        meta = read_json(p / "dense_meta.json")
        obj = cls.__new__(cls)
        obj.dim, obj.kind = meta["dim"], meta["kind"]
        obj.hnsw_m, obj.ef_construction, obj.ef_search = meta["hnsw_m"], meta["ef_construction"], meta["ef_search"]
        obj.max_elements = meta["max_elements"]
        obj._deleted = set(meta.get("deleted", []))
        if obj.kind == "hnswlib":
            obj.index = hnswlib.Index(space="ip", dim=obj.dim)
            obj.index.load_index(str(p / "vectors.hnsw"), max_elements=obj.max_elements, allow_replace_deleted=True)
            obj.index.set_ef(obj.ef_search)
        else:
            flags = faiss.IO_FLAG_MMAP if (mmap and obj.kind == "flat") else 0
            try:
                obj.index = faiss.read_index(str(p / "vectors.faiss"), flags)
            except RuntimeError:
                obj.index = faiss.read_index(str(p / "vectors.faiss"))
        return obj
