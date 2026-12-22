import json

import pytest
import torch
from fastapi.testclient import TestClient

from tests.conftest import TOPICS
from webnet import WebNet
from webnet.models.extract import EvidenceExtractor
from webnet.models.query import QueryAnalyzer, SpellingCorrector, rule_intent, rule_temporal
from webnet.models.trust import TrustEstimator, page_features, url_suspicion


@pytest.fixture()
def docs_dir(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    for k, v in TOPICS.items():
        (d / f"{k}.md").write_text(f"# {k.title()}\n\n{v}")
    (d / "page.html").write_text(
        "<html><head><title>Ocean facts</title><meta name='author' content='A'></head><body>"
        "<nav>skip skip skip skip skip skip</nav><p>The Atlantic Ocean is the second largest ocean "
        "on Earth and separates the Americas from Europe.</p></body></html>"
    )
    (d / "crawl.jsonl").write_text(
        json.dumps(
            {
                "url": "https://example.org/cuda",
                "title": "CUDA",
                "text": "CUDA streams overlap kernel execution with memory copies.",
                "published": "2024-01-01",
            }
        )
        + "\n"
    )
    return d


def test_engine_end_to_end(model_dirs, docs_dir, tmp_path):
    eng = WebNet.from_pretrained(str(model_dirs), index_dir=str(tmp_path / "idx"))
    with pytest.raises(RuntimeError):
        WebNet.from_pretrained(str(model_dirs)).search("x")  # no index or provider configured
    st = eng.index(docs_dir)
    assert st["added"] == 7
    assert eng.index(docs_dir)["skipped_unchanged"] == 7  # incremental
    for mode in ("bm25", "dense", "rrf", "hybrid", "rerank"):
        res = eng.search("cuda kernels memory", top_k=3, mode=mode)
        assert res and res[0].url
        for r in res:
            assert r.citation["url"] == r.url
            ev = r.evidence
            if ev and ev["citation"]:  # citation offsets point into the source document
                c = ev["citation"]
                assert c["url"] == r.url and c["char_end"] > c["char_start"]
    assert eng.search("cuda kernels", mode="bm25")[0].title.lower() in ("gpu", "cuda")
    assert eng.delete([str(docs_dir / "gpu.md")]) == 1
    assert all(r.doc_id != str(docs_dir / "gpu.md") for r in eng.search("gpu kernels", top_k=10, mode="bm25"))
    # persistence: reopen the same index
    eng2 = WebNet.from_pretrained(str(model_dirs), index_dir=str(tmp_path / "idx"))
    assert eng2.search("bread yeast", top_k=1, mode="bm25")[0].title.lower() == "bread"


def test_extraction_citations_are_verbatim(model_dirs):
    ex = EvidenceExtractor.from_pretrained(model_dirs / "extract", answerable_threshold=0.0)
    ctx = TOPICS["python"] + " " + TOPICS["rome"]
    ev = ex.extract("Who created Python?", ctx, url="https://x.org/p", doc_id="p")
    assert ev.citation is not None and ctx[ev.citation.char_start : ev.citation.char_end] == ev.answer
    res = ex.extract_multi(
        "Who created Python?", [{"text": TOPICS["python"], "url": "u1"}, {"text": TOPICS["rome"], "url": "u2"}]
    )
    assert all(a.citation.url in ("u1", "u2") for a in res.answers)
    assert len(ex.score_batch(["q1", "q2"], [TOPICS["gpu"], TOPICS["bread"]])) == 2


def test_query_rules_and_speller():
    assert rule_intent("Who wrote Hamlet?") == "person" and rule_intent("How many moons does Mars have?") == "quantity"
    assert rule_temporal("latest CUDA release") == "recent" and rule_temporal("what happened in 1990") == "specific_date"
    sp = SpellingCorrector({"optimization": 50, "kernel": 40})
    assert sp.correct("cuda optimizaton kernal")[0] == "cuda optimization kernel"
    qa = QueryAnalyzer(speller=sp).analyze("cuda optimizaton and memory coalescing for kernels")
    assert qa.source == "rules" and qa.corrected_query.startswith("cuda optimization") and len(qa.sub_queries) == 2


def test_trust_is_heuristic_with_disclaimer():
    spam = "BUY NOW!!! Click here for a promo code! Act now, limited time, guaranteed miracle! " * 3
    good = "By Maria Lopez. " + TOPICS["rome"] + " According to a study [1]. About us | Contact us"
    est = TrustEstimator()
    s, g = est.estimate(spam, "http://free-win-prize-1234.xyz/x"), est.estimate(good, "https://www.museum.org/rome")
    assert s.quality < g.quality and s.signals["spam"] > g.signals["spam"]
    assert "not a verification" in s.disclaimer
    assert url_suspicion("http://192.168.1.1/login") >= 0.5 and url_suspicion("https://www.wikipedia.org/") == 0
    assert page_features("x", None).shape == (12,)


def test_api(model_dirs, docs_dir, tmp_path, monkeypatch):
    from webnet.api.server import create_app

    monkeypatch.setenv("WEBNET_API_KEYS", "secret")
    monkeypatch.setenv("WEBNET_RATE_LIMIT", "1000")
    eng = WebNet.from_pretrained(str(model_dirs), index_dir=str(tmp_path / "idx"))
    client = TestClient(create_app(eng))
    h = {"x-api-key": "secret"}
    assert client.get("/v1/health").json()["status"] == "ok"
    assert client.post("/v1/search", json={"query": "x"}).status_code == 401
    assert client.post("/v1/search", json={"query": ""}, headers=h).status_code == 422
    assert client.post("/v1/search", json={"query": "x", "top_k": 1000}, headers=h).status_code == 422
    docs = [{"id": k, "url": f"https://e.org/{k}", "title": k, "text": v} for k, v in TOPICS.items()]
    assert client.post("/v1/index", json={"documents": docs}, headers=h).json()["added"] == 5
    r = client.post("/v1/search", json={"query": "bread yeast oven", "top_k": 2, "mode": "rerank"}, headers=h).json()
    keys = {
        "title",
        "url",
        "evidence",
        "semantic_score",
        "lexical_score",
        "relevance_score",
        "source_quality",
        "published",
        "citation",
        "confidence",
    }
    assert keys <= set(r["results"][0]) and r["results"][0]["url"].startswith("https://e.org/")
    assert len(client.post("/v1/embed", json={"texts": ["a", "b"], "dim": 16}, headers=h).json()["embeddings"][0]) == 16
    assert client.post("/v1/embed", json={"texts": ["a"], "dim": 7}, headers=h).status_code == 422
    assert len(client.post("/v1/rerank", json={"query": "q", "documents": ["a", "b"]}, headers=h).json()["results"]) == 2
    assert "intent" in client.post("/v1/query", json={"query": "who founded rome"}, headers=h).json()
    assert "answers" in client.post("/v1/extract", json={"query": "q", "documents": [{"text": "abc def"}]}, headers=h).json()
    assert "quality" in client.post("/v1/trust", json={"text": "hello world"}, headers=h).json()
    assert client.post("/v1/trust", json={"text": "x", "url": "not a url"}, headers=h).status_code == 422
    assert client.get("/v1/models", headers=h).json()["components"]["embed"]["available"]
    assert "webnet_requests_total" in client.get("/v1/metrics").text


def test_rate_limit(model_dirs, monkeypatch):
    from webnet.api.server import create_app

    monkeypatch.delenv("WEBNET_API_KEYS", raising=False)
    monkeypatch.setenv("WEBNET_RATE_LIMIT", "2")
    client = TestClient(create_app(WebNet.from_pretrained(str(model_dirs))))
    codes = [client.post("/v1/query", json={"query": "q"}).status_code for _ in range(4)]
    assert codes[:2] == [200, 200] and 429 in codes[2:]


def test_hub_guard_and_remote_code(model_dirs, tmp_path):
    from transformers import AutoConfig, AutoModel

    from webnet import hub

    with pytest.raises(hub.PublishError):
        hub.prepare_model_repo(model_dirs / "embed", tmp_path / "stage", "user/WebNet-Embed")
    (model_dirs / "embed" / "evaluation_results.json").write_text(
        json.dumps({"production_ready": False, "metrics": {"mrr@10": 0.1}})
    )
    with pytest.raises(hub.PublishError):
        hub.prepare_model_repo(model_dirs / "embed", tmp_path / "stage", "user/WebNet-Embed")
    out = hub.prepare_model_repo(model_dirs / "embed", tmp_path / "stage", "user/WebNet-Embed", experimental=True)
    for f in (
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "modeling_webnet.py",
        "configuration_webnet.py",
        "README.md",
        "LICENSE",
        "requirements.txt",
        "evaluation_results.json",
    ):
        assert (out / f).exists(), f
    card = (out / "README.md").read_text()
    assert "EXPERIMENTAL" in card and "trust_remote_code" in card
    assert "hf_" not in "".join(p.read_text(errors="ignore") for p in out.glob("*.json"))  # no tokens written
    cfg = AutoConfig.from_pretrained(str(out), trust_remote_code=True)
    model = AutoModel.from_pretrained(str(out), trust_remote_code=True)
    assert type(model).__name__ == "WebNetEmbeddingModel" and cfg.auto_map["AutoModel"].endswith("WebNetEmbeddingModel")
    ids = torch.randint(12, 100, (1, 8))
    assert model.encode(ids, torch.ones_like(ids), dim=16).shape == (1, 16)
    # a second, different WebNet repo in the same process must resolve to its own class
    (model_dirs / "rank" / "evaluation_results.json").write_text(json.dumps({"production_ready": False}))
    out2 = hub.prepare_model_repo(model_dirs / "rank", tmp_path / "stage2", "user/WebNet-Rank", experimental=True)
    assert type(AutoModel.from_pretrained(str(out2), trust_remote_code=True)).__name__ == "WebNetRankingModel"
    assert type(AutoModel.from_pretrained(str(out), trust_remote_code=True)).__name__ == "WebNetEmbeddingModel"


def test_onnx_export(model_dirs, tmp_path):
    pytest.importorskip("onnxruntime")
    from webnet.optimization.onnx_export import export_onnx
    from webnet.quantization import quantize_onnx_int8

    for task in ("embed", "rank", "query", "trust", "extract"):
        r = export_onnx(model_dirs / task, tmp_path / f"{task}.onnx")
        assert r["onnx_valid"], r
    q = quantize_onnx_int8(tmp_path / "rank.onnx", tmp_path / "rank8.onnx")
    assert q["size_mb"] < q["source_size_mb"]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_bf16_sdpa():
    from tests.conftest import tiny_config
    from webnet.models import model_for_config

    m = model_for_config(tiny_config("embed", 500)).cuda()
    ids = torch.randint(12, 500, (4, 64), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = m(ids, torch.ones_like(ids), ids, torch.ones_like(ids)).loss
    loss.backward()
    assert torch.isfinite(loss)
