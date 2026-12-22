"""FastAPI server for WebNet.

Environment:
  WEBNET_MODEL_DIR   local folder or Hub id of a WebNet-Base layout (default: checkpoints/base)
  WEBNET_INDEX_DIR   index folder (default: webnet_index)
  WEBNET_API_KEYS    comma-separated API keys; if unset, authentication is disabled (local use only)
  WEBNET_RATE_LIMIT  requests per minute per key/IP (default 120)
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field, HttpUrl

from .. import __version__
from ..inference.providers import LiveSearchError

log = logging.getLogger("webnet.api")


def clean(obj):
    """Make responses strict-JSON safe: numpy scalars -> Python, NaN/inf -> None."""
    import math

    import numpy as np

    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base = {"ts": round(time.time(), 3), "level": record.levelname, "msg": record.getMessage(), "logger": record.name}
        base.update(getattr(record, "extra_fields", {}))
        return json.dumps(base)


# ------------------------------------------------------------------ schemas
class SearchRequest(BaseModel):
    live: bool = Field(False, description="Send the query to SearXNG or Brave instead of searching local documents.")
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(10, ge=1, le=100)
    mode: str = Field("auto", pattern="^(auto|amra|rerank|rrf|hybrid|bm25|dense)$")
    extract: bool = True


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=256)
    is_query: bool = False
    dim: int | None = None


class RerankRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    documents: list[str] = Field(..., min_length=1, max_length=200)
    titles: list[str] | None = None


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)


class ExtractDoc(BaseModel):
    text: str = Field(..., min_length=1, max_length=200_000)
    url: str | None = None
    title: str | None = None
    doc_id: str | None = None


class ExtractRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    documents: list[ExtractDoc] = Field(..., min_length=1, max_length=20)


class TrustRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=200_000)
    url: HttpUrl | None = None
    title: str | None = None


class IndexDoc(BaseModel):
    id: str | None = None
    url: str | None = None
    title: str | None = None
    text: str = Field(..., min_length=1, max_length=2_000_000)
    published: str | None = None


class IndexRequest(BaseModel):
    documents: list[IndexDoc] = Field(..., min_length=1, max_length=1000)
    delete_ids: list[str] = Field(default_factory=list)


# ----------------------------------------------------------- rate limiting
class TokenBucket:
    def __init__(self, per_minute: int) -> None:
        self.rate = per_minute / 60.0
        self.capacity = float(per_minute)
        self.state: dict[str, tuple[float, float]] = {}
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self.lock:
            tokens, last = self.state.get(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens < 1:
                self.state[key] = (tokens, now)
                return False
            self.state[key] = (tokens - 1, now)
            return True


class Metrics:
    def __init__(self) -> None:
        self.requests: dict[tuple[str, int], int] = defaultdict(int)
        self.latency_sum: dict[str, float] = defaultdict(float)
        self.latency_count: dict[str, int] = defaultdict(int)
        self.lock = threading.Lock()

    def observe(self, path: str, status: int, seconds: float) -> None:
        with self.lock:
            self.requests[(path, status)] += 1
            self.latency_sum[path] += seconds
            self.latency_count[path] += 1

    def render(self) -> str:
        out = ["# TYPE webnet_requests_total counter"]
        out += [f'webnet_requests_total{{path="{p}",status="{s}"}} {n}' for (p, s), n in sorted(self.requests.items())]
        out += ["# TYPE webnet_request_seconds summary"]
        for p in sorted(self.latency_count):
            out += [
                f'webnet_request_seconds_sum{{path="{p}"}} {self.latency_sum[p]:.6f}',
                f'webnet_request_seconds_count{{path="{p}"}} {self.latency_count[p]}',
            ]
        return "\n".join(out) + "\n"


def create_app(engine=None) -> FastAPI:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    if not log.handlers:
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    app = FastAPI(
        title="WebNet API",
        version=__version__,
        description="Neural search: retrieval, reranking, query understanding, source quality and evidence "
        "extraction. Source-quality scores are heuristics, not fact verification.",
    )
    keys = {k.strip() for k in os.environ.get("WEBNET_API_KEYS", "").split(",") if k.strip()}
    bucket = TokenBucket(int(os.environ.get("WEBNET_RATE_LIMIT", "120")))
    metrics = Metrics()
    state: dict = {"engine": engine}
    lock = threading.Lock()
    if not keys:
        log.warning("WEBNET_API_KEYS not set: authentication disabled (bind to localhost only)")

    def get_engine():
        if state["engine"] is None:
            with lock:
                if state["engine"] is None:
                    from ..inference.engine import WebNet

                    state["engine"] = WebNet.from_pretrained(
                        os.environ.get("WEBNET_MODEL_DIR", "checkpoints/base"),
                        index_dir=os.environ.get("WEBNET_INDEX_DIR", "webnet_index"),
                    )
        return state["engine"]

    async def guard(request: Request) -> str:
        key = request.headers.get("x-api-key") or (request.headers.get("authorization", "").removeprefix("Bearer ").strip())
        if keys and key not in keys:
            raise HTTPException(401, "invalid or missing API key")
        ident = key or (request.client.host if request.client else "anon")
        if not bucket.allow(ident):
            raise HTTPException(429, "rate limit exceeded")
        return ident

    @app.middleware("http")
    async def observe(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["x-request-id"] = rid
            return response
        finally:
            dt = time.perf_counter() - t0
            metrics.observe(request.url.path, status, dt)
            log.info(
                "request",
                extra={"extra_fields": {"rid": rid, "path": request.url.path, "status": status, "ms": round(1000 * dt, 2)}},
            )

    def need(component, name: str):
        if component is None:
            raise HTTPException(503, f"{name} model not available in the loaded WebNet folder")
        return component

    @app.get("/", include_in_schema=False)
    async def home():
        return FileResponse(Path(__file__).with_name("index.html"))

    @app.post("/v1/search", dependencies=[Depends(guard)])
    async def search(req: SearchRequest):
        eng = get_engine()
        try:
            opts = {"live": True} if req.live else {}
            res = await run_in_threadpool(eng.search, req.query, req.top_k, req.mode, 100, req.extract, **opts)
        except LiveSearchError as e:
            raise HTTPException(502, str(e)) from e
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from e
        return clean({"query": req.query, "results": [r.to_dict() for r in res]})

    @app.post("/v1/embed", dependencies=[Depends(guard)])
    async def embed(req: EmbedRequest):
        emb = need(get_engine().embedder, "embedding")
        if req.dim is not None and req.dim not in emb.dims:
            raise HTTPException(422, f"dim must be one of {emb.dims}")
        vecs = await run_in_threadpool(emb.encode, req.texts, req.is_query, req.dim)
        return {"dim": int(vecs.shape[1]), "embeddings": vecs.round(6).tolist()}

    @app.post("/v1/rerank", dependencies=[Depends(guard)])
    async def rerank(req: RerankRequest):
        rr = need(get_engine().reranker, "ranking")
        out = await run_in_threadpool(rr.score, req.query, req.documents, req.titles)
        order = sorted(range(len(req.documents)), key=lambda i: -out["scores"][i])
        return clean(
            {"results": [{"index": i, "score": float(out["scores"][i]), "logit": float(out["logits"][i])} for i in order]}
        )

    @app.post("/v1/query", dependencies=[Depends(guard)])
    async def query(req: QueryRequest):
        return clean((await run_in_threadpool(get_engine().query_analyzer.analyze, req.query)).to_dict())

    @app.post("/v1/extract", dependencies=[Depends(guard)])
    async def extract(req: ExtractRequest):
        ex = need(get_engine().extractor, "extraction")
        res = await run_in_threadpool(ex.extract_multi, req.query, [d.model_dump() for d in req.documents])
        return clean(res.to_dict())

    @app.post("/v1/trust", dependencies=[Depends(guard)])
    async def trust(req: TrustRequest):
        rep = await run_in_threadpool(get_engine().trust.estimate, req.text, str(req.url) if req.url else None, req.title)
        return clean(rep.to_dict())

    @app.post("/v1/index", dependencies=[Depends(guard)])
    async def index(req: IndexRequest):
        eng = get_engine()
        res = await run_in_threadpool(eng.index, [d.model_dump() for d in req.documents])
        if req.delete_ids:
            res["deleted"] = await run_in_threadpool(eng.delete, req.delete_ids)
        return res

    @app.get("/v1/models", dependencies=[Depends(guard)])
    async def models():
        eng = get_engine()
        comps = {}
        for name in ("query", "embed", "rank", "trust", "extract"):
            d = eng._component_dir(name)
            comps[name] = {"loaded_from": str(d) if d else None, "available": d is not None}
        comps["amra"] = {"available": eng.amra is not None}
        return {"version": __version__, "components": comps}

    @app.get("/v1/health")
    async def health():
        eng = state["engine"]
        idx = eng._open_index() if eng is not None else None
        return {
            "status": "ok",
            "version": __version__,
            "engine_loaded": eng is not None,
            "index": idx.stats() if idx is not None else None,
        }

    @app.get("/v1/metrics", response_class=PlainTextResponse)
    async def prom_metrics():
        return metrics.render()

    return app


app = create_app() if os.environ.get("WEBNET_CREATE_APP", "0") == "1" else None
