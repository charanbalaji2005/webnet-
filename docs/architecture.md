# Architecture

## Encoder (shared by every model)

`webnet/models/modeling_webnet.py` (self-contained, Hub-loadable).

| Component | Choice | Why |
|---|---|---|
| Positions | Rotary embeddings, computed per forward for any length | no length-specific parameters; dynamic sequence lengths |
| Norm | RMSNorm, pre-norm | stable training at small batch sizes |
| FFN | SwiGLU, inner size ≈ 8/3·d (multiple of 64) | better quality per parameter than GELU MLPs |
| Attention | Grouped-query (`num_key_value_heads` < heads), bidirectional | fewer K/V parameters; SDPA picks flash / memory-efficient kernels on GPU |
| Masking | boolean key-padding mask passed to SDPA | padding-invariant outputs (tested) |
| Memory | `enable_gradient_checkpointing()` | fits target sizes into 6 GB |
| Adaptive compute | early-exit heads at `early_exit_layers` (query intent, rank score) with deep supervision; optional sequence-level layer router (off by default; no benchmark has shown a benefit yet) | |
| Pooling | mean (default) or CLS | |

Dynamic padding: collators pad to the longest item in each batch; `Embedder` sorts by length before batching.

## Task heads

* **Query** — intent (8 answer-type classes), temporal intent (4), ambiguity (binary), entity BIO tags, keyword tags, decomposition split points, and a SPLADE-style vocabulary expansion head tied to the input embedding matrix. `QueryAnalyzer` adds spelling correction (edit-distance candidates over the corpus vocabulary, ranked by frequency and the expansion head), reformulation (corrected keywords + top expansions) and rule fall-backs.
* **Embed** — shared or separate query/document encoders, linear projection, Matryoshka InfoNCE over every prefix size, symmetric loss, in-batch + mined hard negatives, curriculum sampling.
* **Rank** — cross-encoder on `[CLS] query [SEP] doc`; external features (normalised BM25, freshness, trust, length) with an availability mask (missing features are zeroed and flagged; random feature dropout during training); pointwise / pairwise RankNet / listwise softmax / hybrid losses; auxiliary lexical/evidence/completeness heads; calibration temperature+bias stored in the checkpoint; `adaptive_depth()` chooses how many candidates to rerank.
* **Trust** — encoder + 12 interpretable page features → 10 signal probabilities + overall quality; MC-dropout uncertainty; transparent rule fall-back.
* **Extract** — start/end span head restricted to passage tokens (CLS = no answer), answerable head, per-token evidence-sentence head; sliding windows with stride; exact best-span search; every answer is a verbatim slice with URL + character offsets (asserted in code).

## Pipeline (`webnet/inference/engine.py`)

```
query ─► QueryAnalyzer ─► corrected query
          │                    ├─► Tantivy BM25 top-100 ┐
          │                    └─► FAISS dense top-100  ┴─► candidate chunks (union, exact cosine for all)
          ▼
   cheap signals (semantic, keyword, quality, temporal, completeness, intent)
          ▼
   AMRA(cheap) ── confident? ──yes──► results
          │ no
          ▼  learned candidate selection
   cross-encoder + evidence extraction on selected candidates
          ▼
   AMRA(full) ─► cascade ranking ─► group by document ─► evidence + citations ─► SearchResult
```

Modes: `amra` (default when AMRA weights exist), `rerank` (RRF + cross-encoder with adaptive depth), `rrf`, `hybrid` (fixed 0.5/0.5), `bm25`, `dense`.

## Indexing

SQLite document/chunk store, Tantivy lexical index (in-memory BM25 fallback), FAISS `IndexIDMap2` (flat, memory-mapped on load) or HNSW (FAISS or hnswlib). Re-indexing unchanged content is skipped by content hash; changed documents replace their chunks in all indexes; deletion removes them everywhere.
