"""WebNetProcessor (input formatting + tokenisation) and WebNetPipeline (task-level API).

proc = WebNetProcessor.from_pretrained("USERNAME/WebNet-Rank")
batch = proc.pairs("what is cuda", ["CUDA is a parallel computing platform ..."])

pipe = WebNetPipeline.from_pretrained("USERNAME/WebNet-Embed")
vectors = pipe(["first passage", "second passage"])
"""

from __future__ import annotations

from pathlib import Path

from .models.formatting import format_doc, format_query, format_trust_input


class WebNetProcessor:
    def __init__(self, tokenizer, max_query_len: int = 64, max_len: int = 384) -> None:
        self.tokenizer = tokenizer
        self.max_query_len = max_query_len
        self.max_len = max_len

    @classmethod
    def from_pretrained(cls, path: str, **kw) -> WebNetProcessor:
        from .tokenizer import load_tokenizer

        p = Path(path)
        if not p.exists():
            from huggingface_hub import snapshot_download

            p = Path(snapshot_download(path, allow_patterns=["tokenizer*", "special_tokens_map.json"]))
        return cls(load_tokenizer(p), **kw)

    def queries(self, queries: list[str], return_tensors: str = "pt"):
        return self.tokenizer(
            [format_query(q) for q in queries],
            padding=True,
            truncation=True,
            max_length=self.max_query_len,
            return_tensors=return_tensors,
        )

    def documents(self, docs: list[str], titles: list[str | None] | None = None, return_tensors: str = "pt"):
        titles = titles or [None] * len(docs)
        return self.tokenizer(
            [format_doc(d, t) for d, t in zip(docs, titles)],
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors=return_tensors,
        )

    def pairs(self, query: str, docs: list[str], titles: list[str | None] | None = None, return_tensors: str = "pt"):
        titles = titles or [None] * len(docs)
        return self.tokenizer(
            [format_query(query)] * len(docs),
            [format_doc(d, t) for d, t in zip(docs, titles)],
            padding=True,
            truncation="only_second",
            max_length=self.max_len,
            return_tensors=return_tensors,
        )

    def pages(self, texts: list[str], urls: list[str | None] | None = None, return_tensors: str = "pt"):
        urls = urls or [None] * len(texts)
        return self.tokenizer(
            [format_trust_input(t, u) for t, u in zip(texts, urls)],
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors=return_tensors,
        )


class WebNetPipeline:
    """Task-dispatching wrapper: embed -> vectors, rank -> scores, query -> analysis,
    trust -> quality reports, extract -> evidence."""

    def __init__(self, task: str, impl) -> None:
        self.task = task
        self.impl = impl

    @classmethod
    def from_pretrained(cls, path: str, device: str | None = None) -> WebNetPipeline:
        from .models import WebNetConfig
        from .models.embed import Embedder
        from .models.extract import EvidenceExtractor
        from .models.query import QueryAnalyzer
        from .models.rank import Reranker
        from .models.trust import TrustEstimator

        p = Path(path)
        if not p.exists():
            from huggingface_hub import snapshot_download

            p = Path(snapshot_download(path))
        task = WebNetConfig.from_pretrained(str(p)).task
        impl = {
            "embed": Embedder,
            "rank": Reranker,
            "query": QueryAnalyzer,
            "trust": TrustEstimator,
            "extract": EvidenceExtractor,
        }[task].from_pretrained(p, device=device)
        return cls(task, impl)

    def __call__(self, *args, **kw):
        if self.task == "embed":
            texts = args[0]
            return self.impl.encode(texts, is_query=kw.pop("is_query", False), **kw)
        if self.task == "rank":
            return self.impl.score(*args, **kw)
        if self.task == "query":
            return self.impl.analyze(*args, **kw)
        if self.task == "trust":
            return self.impl.estimate(*args, **kw)
        if self.task == "extract":
            q, docs = args[0], args[1]
            if isinstance(docs, str):
                return self.impl.extract(q, docs, **kw)
            return self.impl.extract_multi(q, docs, **kw)
        raise ValueError(self.task)
