# Datasets, licences and supervision

WebNet never redistributes datasets; loaders download from the official source. The registry with licence notes is in `webnet/datasets/registry.py` (`webnet dataset list`). Check the publisher's current terms before training or releasing models.

| Dataset | Used for | Licence (summary) | Status in this repo |
|---|---|---|---|
| SQuAD 2.0 | Extract, Embed/Rank pairs, Query weak labels, Trust base text | CC BY-SA 4.0 | **used** (downloaded from the official GitHub repo) |
| MS MARCO | Embed, Rank | research / non-commercial terms | loader implemented (`stream_ms_marco`); not downloadable in the build environment |
| TREC DL 2019/2020 | Rank evaluation only | as MS MARCO | evaluation only |
| BEIR | zero-shot evaluation | per subset | `webnet evaluate --dataset beir` |
| Natural Questions | Extract, Embed | CC BY-SA 3.0 | loader implemented |
| MIRACL | multilingual Embed | Apache 2.0 | loader implemented |
| Wikipedia | MLM pretraining, tokenizer | CC BY-SA 4.0 / GFDL | loader implemented |
| C4 (Common Crawl subset) | pretraining, Trust | ODC-BY + Common Crawl ToU | loader implemented |
| WikiQA | Rank, Extract | Microsoft Research licence | loader via HF id |
| HotpotQA | decomposition, multi-doc evidence | CC BY-SA 4.0 | loader implemented |
| WEBSPAM-UK2007 | Trust (human spam labels) | research use | manual download |

## Preparation pipeline (`webnet dataset prepare`)

1. Resumable download (HTTP Range) + SHA-256 manifest (`data/manifest.json`) for version tracking.
2. Split SQuAD *train* by article title 90/10 into train/validation; the official *dev* set is the held-out **test** set (no shared titles; asserted in `prepare_stats.json`).
3. Exact + MinHash near-duplicate removal of passages within each split.
4. Test isolation check: 13-gram overlap between training passages and test passages (reported, not hidden: in the build run 11/1,204 test passages share at least one 13-gram with training text, 0.9%).
5. Hard negatives: BM25 top-30 excluding the gold passage and any passage containing a gold answer string (false-negative filter); BM25 scores kept for the ranker's feature input and curriculum difficulty.
6. Relevance label validation (no empty texts, positive never listed as negative, no duplicate negatives).
7. Language identification (Unicode-script + stop-word heuristic in `webnet/textutils.py`) and Gopher/C4-style quality filters are available for web corpora (`webnet/datasets/processing.py`).

The tokenizer is trained on the SQuAD *train file* only (passages, questions, titles), never on test text.

## Real vs weak supervision

* **Real labels**: passage relevance (question → gold paragraph), answer spans, unanswerable flags (SQuAD 2.0).
* **Weak labels (documented rules)**: Query intent = answer type from the question form (who/when/where/how many…); temporal intent from regexes; entities from capitalised spans; ambiguity = bare article-title queries; keywords = question words present in the passage; expansion targets = content words of the answer sentence; decomposition from synthetic two-question compounds; spelling robustness from synthetic typos.
* **Trust**: real passages plus programmatic corruptions (ads, clickbait, duplication, manipulative phrases, suspicious URLs, bylines/citations) scored by the transparent rules in `webnet/models/trust`. The neural model therefore *distils those rules* — it is not trained on human spam judgements unless you supply a labelled spam dataset. Trust scores are page-quality heuristics, never fact verification.

Web-search intents such as navigational/transactional are **not** learned (no labelled data was available); the intent head predicts answer types.
