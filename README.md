# WebNet

**Lightweight neural information retrieval, trained from scratch.** WebNet is a family of small Transformer encoders and a search pipeline for AI agents, RAG systems and search engines:

| Model | Target params | Counted params (`target` preset) | Function |
|---|---|---|---|
| WebNet-Query | 10M | 10.19M | query understanding (intent, temporal intent, ambiguity, entities, keywords, expansion, decomposition, spelling) |
| WebNet-Embed | 25M | 24.29M | dual-encoder dense retrieval, Matryoshka 128/256/384-d |
| WebNet-Rank | 20M | 19.58M | cross-encoder reranking, calibrated scores, adaptive depth |
| WebNet-Trust | 5M | 4.78M | source-quality signals + uncertainty (heuristic, **not** fact-checking) |
| WebNet-Extract | 15M | 14.69M | extractive QA / evidence sentences / unanswerable detection / exact citations |
| WebNet-Base | 75M | 73.5M (sum) | unified pipeline: BM25 (Tantivy) + FAISS + AMRA + rerank + trust + evidence |

Counts are computed by `webnet.models.count_parameters` with the default 16,395-token vocabulary (`pytest tests/test_models.py` checks every model is within 15% of its target).

> **Status — read this first.** The architecture, training framework, search engine, crawler, API, CLI, ONNX/quantization and Hub tooling are implemented and tested. The checkpoints produced in this repository were trained **on CPU for minutes** (small `mini` configs, SQuAD 2.0 only) to validate the pipeline end to end. They are **not** production models and the publishing tool refuses to push them as such. Producing competitive models needs the `target` configs trained on a GPU with MS MARCO / NQ / MIRACL etc. (see [Remaining training](#remaining-training)).

## Install

### Windows PowerShell

Use Python 3.13 for the Windows FAISS wheel. From the repository root with uv installed, run

```powershell
uv venv --python 3.13 .venv313
uv pip install --python .venv313 -e ".[serve]"
.\.venv313\Scripts\webnet.exe index .\docs
.\.venv313\Scripts\webnet.exe serve
```

Open http://127.0.0.1:8000/ for the search page or http://127.0.0.1:8000/docs for the API. On later runs, only the last command is needed unless the documents change.
For training and export dependencies, also run `uv pip install --python .venv313 -r requirements.txt`.

### Live internet search on Windows

Start Docker Desktop in Linux container mode. From the project root run

```powershell
.\scripts\start-live.ps1
```

The launcher starts SearXNG on localhost port 8080 and WebNet on port 8001.
Open http://127.0.0.1:8001/ and select **Live web**, or visit http://127.0.0.1:8001/docs and try POST /v1/search with

```json
{"query":"site:amazon.in laptop","live":true,"top_k":5}
```

Only live requests send the query to the provider. WebNet ranks up to 20
returned snippets. Omit `live` to search local documents. A 502 indicates
a provider error. Check http://127.0.0.1:8080/search?q=test&format=json
for JSON results after the container starts.

For an existing SearXNG service, set `WEBNET_SEARXNG_URL` before launching.
For Brave instead, set `$env:WEBNET_SEARCH_PROVIDER = "brave"` and supply
`BRAVE_API_KEY` in the environment. Both options skip Docker startup.
The CLI supports `.\.venv313\Scripts\webnet.exe search "laptop" --live`.
Stop WebNet with Ctrl+C and the local provider with
`docker compose --profile live stop searxng`.

### Full development install

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build for your GPU
pip install -e ".[all,dev]"
webnet doctor
```

The crawler is a single Go binary with no third-party dependencies: `cd crawler && go build -o webnet-crawler .` (Go ≥ 1.22).

## Quick start

```python
from webnet import WebNet

engine = WebNet.from_pretrained("USERNAME/WebNet-Base")   # or a local folder such as checkpoints/base
engine.index("./documents")                                # folder of .md/.txt/.html/.json/.jsonl or crawler output

for r in engine.search("How does GPU kernel optimization work?", top_k=5):
    print(r.title, r.url, r.relevance_score)
    print(r.evidence)   # verbatim answer span + source URL + character offsets, or None
```

**Live web search needs an index or a provider.** Model weights cannot reach the internet. Either crawl and index pages (`webnet crawl https://example.com --index`) or pass a legitimate search provider (`webnet.inference.providers`: self-hosted SearXNG, Brave Search API); WebNet then ranks, assesses and extracts evidence from those results.

Individual models:

```python
from webnet import WebNetPipeline
embed = WebNetPipeline.from_pretrained("USERNAME/WebNet-Embed")
vecs = embed(["passage one", "passage two"], dim=128)          # Matryoshka prefix
rank = WebNetPipeline.from_pretrained("USERNAME/WebNet-Rank")
scores = rank("what is cuda", ["CUDA is ...", "Bread is ..."])["scores"]
```

With plain `transformers` (custom architecture ⇒ `trust_remote_code=True`; the code executed is `configuration_webnet.py` + `modeling_webnet.py` from the repo — PyTorch only, no network/file access — review it first):

```python
from transformers import AutoModel, AutoTokenizer
model = AutoModel.from_pretrained("USERNAME/WebNet-Embed", trust_remote_code=True)
```

## CLI

```
webnet doctor
webnet dataset prepare                 # SQuAD 2.0: download (resumable), split by article, dedup, contamination check, hard negatives
webnet tokenizer train
webnet train query|embed|rank|trust|extract [--profile gpu6] [--preset target] [--resume]
webnet train all --resume              # sequential training + assembly of WebNet-Base
webnet crawl https://example.com --index
webnet index ./documents
webnet search "CUDA optimization" --top-k 10
webnet evaluate --dataset squad        # or --dataset beir --subset scifact (needs Hub access)
webnet benchmark
webnet export --format onnx --model-dir checkpoints/base/embed
webnet quantize --precision int8
webnet serve                           # FastAPI, OpenAPI docs at /docs
hf auth login && webnet push --model all --username USERNAME
```

Training profiles: `configs/train_cpu.yaml`, `train_gpu_6gb.yaml` (RTX 4050 laptop: BF16 + gradient checkpointing, one model at a time), `train_gpu_12gb.yaml`, `train_gpu_24gb.yaml`, `train_cloud.yaml` (multi-GPU via `torchrun`). The trainer halves micro-batches automatically on CUDA OOM. On Windows 11 use WSL Ubuntu or native Python; both are covered by CI (`ubuntu-latest`, `windows-latest`).

## REST API

`POST /v1/search /v1/embed /v1/rerank /v1/query /v1/extract /v1/trust /v1/index`, `GET /v1/models /v1/health /v1/metrics`. API keys via `WEBNET_API_KEYS`, token-bucket rate limiting (`WEBNET_RATE_LIMIT`), JSON structured logs, Prometheus metrics, pydantic validation. Search results carry title, URL, evidence, semantic/lexical/final scores, source-quality estimate and uncertainty, publication date, citation metadata and confidence.

## How it works

* **Architecture** — bidirectional pre-norm Transformer: RoPE, RMSNorm, SwiGLU, grouped-query attention through PyTorch SDPA (flash / memory-efficient kernels on GPU), gradient checkpointing, confidence-based early-exit heads, optional layer router, tied token embeddings for vocabulary heads. See [docs/architecture.md](docs/architecture.md).
* **AMRA** — `RankingScore(q,d) = Σ wᵢ(q)·sᵢ(q,d)` with a gating MLP over a query descriptor and the signal-availability mask; masked softmax handles missing signals; calibrated probability; uncertainty from signal disagreement + gate entropy; cascade with early exit and learned candidate selection before the expensive cross-encoder/evidence signals. See [docs/amra.md](docs/amra.md).
* **Data** — [docs/datasets.md](docs/datasets.md) lists sources, licences, and which supervision is real vs weak.

## Measured results

<!-- RESULTS:BEGIN -->
All numbers below were produced by `webnet evaluate --dataset squad` / `webnet benchmark` on the CPU-trained `mini` checkpoints (2 CPU cores, minutes of training each). They validate the pipeline; they are not competitive results.

**Training runs**

| model | params | steps | minutes | stop |
|---|---|---|---|---|
| embed | 4.81M | 638 | 30 | time_budget |
| rank | 4.85M | 1213 | 30 | time_budget |
| extract | 4.81M | 2318 | 30 | time_budget |
| query | 2.73M | 1138 | 8 | time_budget |
| trust | 2.50M | 1000 | 7 | max_steps |

**First-stage retrieval** — SQuAD 2.0 test (official dev) passages: 1,204 passages, 5,928 answerable questions.

| system | MRR@10 | nDCG@10 | R@10 | R@100 |
|---|---|---|---|---|
| bm25 | 0.868 | 0.892 | 0.962 | 0.994 |
| dense | 0.147 | 0.185 | 0.309 | 0.688 |
| rrf | 0.453 | 0.528 | 0.774 | 0.994 |
| hybrid | 0.705 | 0.763 | 0.941 | 0.993 |
| dense@64d | 0.147 | 0.185 | 0.309 | 0.689 |
| dense@128d | 0.146 | 0.185 | 0.309 | 0.687 |
| dense@192d | 0.147 | 0.185 | 0.309 | 0.688 |

**Second stage (same candidates per query: BM25 top-20 ∪ dense top-20, RRF order, 600 test queries; candidate recall 0.985; AMRA trained on 600 validation queries; learned rows = mean of 3 seeds)**

| system | MRR@10 | nDCG@10 | R@1 | R@5 |
|---|---|---|---|---|
| AMRA - intent | 0.876 | 0.900 | 0.817 | 0.958 |
| AMRA (query-conditioned, all signals) | 0.876 | 0.900 | 0.817 | 0.958 |
| AMRA - quality | 0.876 | 0.900 | 0.816 | 0.958 |
| AMRA - completeness | 0.876 | 0.900 | 0.816 | 0.958 |
| AMRA - evidence | 0.876 | 0.900 | 0.816 | 0.958 |
| AMRA - keyword | 0.876 | 0.899 | 0.814 | 0.958 |
| AMRA - semantic | 0.875 | 0.899 | 0.815 | 0.957 |
| Cross-encoder rerank | 0.875 | 0.899 | 0.813 | 0.957 |
| Learned global weights (no query conditioning) | 0.875 | 0.899 | 0.814 | 0.957 |
| BM25 only | 0.872 | 0.897 | 0.810 | 0.955 |
| AMRA - rerank | 0.872 | 0.896 | 0.810 | 0.955 |
| AMRA cheap signals only | 0.872 | 0.896 | 0.810 | 0.955 |
| Fixed uniform weights (all signals) | 0.856 | 0.884 | 0.785 | 0.950 |
| Fixed hybrid 0.5/0.5 (dense+BM25) | 0.842 | 0.873 | 0.768 | 0.935 |
| RRF (candidate order) | 0.500 | 0.594 | 0.342 | 0.705 |
| Dense only | 0.140 | 0.180 | 0.077 | 0.223 |

- AMRA vs Cross-encoder rerank: ΔMRR@10 = +0.0015, 95% CI [-0.0039, +0.0070], p = 0.614
- AMRA vs Learned global weights (no query conditioning): ΔMRR@10 = +0.0015, 95% CI [-0.0008, +0.0045], p = 0.286
- Calibration (ECE): {"amra_ece": 0.0338, "cross_encoder_ece": 0.022}
- Early exit: 0.0% of queries skip expensive signals; cascade MRR@10 0.877

**Extraction** — SQuAD 2.0 test, 11,873 questions: EM 46.7, F1 47.0 (has-answer F1 1.2, no-answer accuracy 92.7); always-abstain baseline EM 50.1, F1 50.1.

**Efficiency (CPU, 2 threads)**

| operation | P50 ms | P95 ms | P99 ms |
|---|---|---|---|
| query_analyze_b1 | 2.6 | 2.8 | 2.9 |
| embed_query_b1 | 1.8 | 1.9 | 1.9 |
| embed_docs_b32 | 177.6 | 190.0 | 192.5 |
| rerank_20_pairs | 147.9 | 153.1 | 153.1 |
| extract_10_passages | 68.9 | 78.6 | 83.4 |
| trust_b1 | 14.9 | 19.9 | 20.0 |
| bm25_query_1204_passages | 0.1 | 0.1 | 0.1 |
| end-to-end search_bm25 | 131.5 | 180.4 | 186.2 |
| end-to-end search_rrf | 132.5 | 166.1 | 169.5 |
| end-to-end search_rerank | 373.0 | 401.3 | 407.8 |
| end-to-end search_amra | 389.0 | 832.1 | 873.9 |

- Embed MRR@10 (300 queries): PyTorch 0.149, ONNX FP32 0.149, ONNX INT8 0.149; size 18.5 → 4.8 MiB
- Rank MRR@10 (BM25 top-20, 150 queries): PyTorch 0.829, ONNX FP32 0.829, ONNX INT8 0.828
- Index of 1,204 documents / 1,457 chunks: 5.7 MiB on disk

External neural baselines (MiniLM, BGE-small, BGE-M3, SPLADE, ColBERT, DPR) were **not run**: baseline model weights were not available in the benchmark environment. `scripts/run_external_baselines.py` runs them where the weights can be downloaded.

<!-- RESULTS:END -->

## Remaining training

What the current checkpoints are not: trained on web-scale data, trained at target size, multilingual, or benchmarked on BEIR/MS MARCO/TREC-DL (those datasets could not be downloaded in the build environment). To get there:

1. `webnet doctor` on the GPU machine; pick `configs/train_gpu_6gb.yaml` (RTX 4050) or larger.
2. Add MS MARCO / NQ / MIRACL / HotpotQA through the streaming loaders in `webnet/datasets/loaders.py` (licences in `docs/datasets.md`; MS MARCO is non-commercial).
3. `webnet train all --preset target --profile gpu6`, then `webnet evaluate --dataset squad` and `--dataset beir`.
4. Only when `evaluation_results.json` has `"production_ready": true` (set it yourself after reviewing the numbers) will `webnet push` publish without `--experimental`.

## Repository layout

`webnet/` (models, tokenizer, training, datasets, retrieval, indexing, inference, evaluation, optimization, quantization, hub, api, cli) · `crawler/` (Go) · `configs/` · `scripts/` · `benchmarks/` (generated) · `research/paper/` (IEEE LaTeX, tables generated from benchmarks) · `tests/` · `docs/`.

The lexical engine is Tantivy (Rust) through its Python bindings, so there is no separate `search-core` service; the crawler is the standalone Go component.

## License

Apache-2.0 (see `LICENSE`). Datasets keep their own licences: SQuAD 2.0 is CC BY-SA 4.0; MS MARCO is research-only. See `docs/datasets.md`.
