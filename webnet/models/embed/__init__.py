"""WebNet-Embed inference helper: batched, cached, Matryoshka-aware encoding."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from ...utils import best_amp_dtype, select_device, stable_hash
from ..formatting import format_doc, format_query
from ..modeling_webnet import WebNetEmbeddingModel


class LRUCache:
    def __init__(self, capacity: int = 50_000) -> None:
        self.capacity = capacity
        self.data: OrderedDict[str, np.ndarray] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> np.ndarray | None:
        v = self.data.get(key)
        if v is None:
            self.misses += 1
            return None
        self.data.move_to_end(key)
        self.hits += 1
        return v

    def put(self, key: str, value: np.ndarray) -> None:
        self.data[key] = value
        self.data.move_to_end(key)
        while len(self.data) > self.capacity:
            self.data.popitem(last=False)


class Embedder:
    def __init__(
        self,
        model: WebNetEmbeddingModel,
        tokenizer,
        device: str | torch.device | None = None,
        max_query_len: int = 64,
        max_doc_len: int = 256,
        cache_size: int = 50_000,
        use_amp: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = select_device(str(device) if device else None)
        self.model.to(self.device).eval()
        self.max_query_len = max_query_len
        self.max_doc_len = max_doc_len
        self.cache = LRUCache(cache_size)
        self.amp_dtype = best_amp_dtype(self.device) if use_amp else None

    @classmethod
    def from_pretrained(cls, path: str | Path, device: str | None = None, **kw) -> Embedder:
        from ...tokenizer import load_tokenizer

        return cls(WebNetEmbeddingModel.from_pretrained(str(path)), load_tokenizer(path), device, **kw)

    @property
    def dims(self) -> list[int]:
        return list(self.model.config.matryoshka_dims)

    @torch.inference_mode()
    def _encode_raw(self, texts: list[str], is_query: bool, max_len: int, batch_size: int) -> np.ndarray:
        order = np.argsort([-len(t) for t in texts])  # length bucketing => less padding
        out = np.zeros((len(texts), self.model.config.embedding_dim), dtype=np.float32)
        for i in range(0, len(texts), batch_size):
            idx = order[i : i + batch_size]
            enc = self.tokenizer([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            ids, mask = enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)
            with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
                emb = self.model.encode(ids, mask, is_query=is_query, normalize=False)
            out[idx] = emb.float().cpu().numpy()
        return out

    def encode(
        self,
        texts: list[str],
        is_query: bool = False,
        dim: int | None = None,
        batch_size: int = 64,
        titles: list[str | None] | None = None,
        use_cache: bool = True,
    ) -> np.ndarray:
        """Return L2-normalised float32 embeddings of shape (n, dim)."""
        if is_query:
            formatted = [format_query(t) for t in texts]
        else:
            titles = titles or [None] * len(texts)
            formatted = [format_doc(t, ti) for t, ti in zip(texts, titles)]
        keys = [("q:" if is_query else "d:") + stable_hash(t) for t in formatted]
        full = np.zeros((len(texts), self.model.config.embedding_dim), dtype=np.float32)
        todo = []
        for i, k in enumerate(keys):
            hit = self.cache.get(k) if use_cache else None
            if hit is None:
                todo.append(i)
            else:
                full[i] = hit
        if todo:
            raw = self._encode_raw(
                [formatted[i] for i in todo], is_query, self.max_query_len if is_query else self.max_doc_len, batch_size
            )
            for j, i in enumerate(todo):
                full[i] = raw[j]
                if use_cache:
                    self.cache.put(keys[i], raw[j])
        if dim is not None:
            if dim not in self.dims:
                raise ValueError(f"dim must be one of {self.dims}")
            full = full[:, :dim]
        norms = np.linalg.norm(full, axis=1, keepdims=True)
        return full / np.clip(norms, 1e-12, None)

    def encode_queries(self, queries: list[str], **kw) -> np.ndarray:
        return self.encode(queries, is_query=True, **kw)

    def encode_documents(self, docs: list[str], **kw) -> np.ndarray:
        return self.encode(docs, is_query=False, **kw)
