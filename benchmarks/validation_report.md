# Validation report (10/10 steps passed)

## 1. Dependency validation — passed (0.63 s)

```json
{
 "python": "3.13.18",
 "torch": "2.15.0+cu132",
 "cuda": false,
 "transformers": "5.27.1",
 "tokenizers": "0.23.3",
 "safetensors": "0.8.0",
 "faiss": "1.16.1",
 "hnswlib": "ok",
 "tantivy": "tantivy v0.27.0, index_format v7",
 "onnx": "1.23.2",
 "onnxruntime": "1.29.0",
 "fastapi": "0.168.1",
 "typer": "0.29.3",
 "rich": "ok",
 "huggingface_hub": "2.7.0",
 "scipy": "1.18.1",
 "numpy": "2.5.3"
}
```

## 2. Tokenizer training — passed (0.28 s)

```json
{
 "vocab_size": 16395,
 "train_seconds": 4.532666921615601,
 "training_texts": 168389,
 "dev_compression": {
  "bytes_per_token": 4.535486047339718,
  "tokens_per_word": 1.4005538275785137,
  "num_texts": 1204,
  "num_tokens": 213436
 }
}
```

## 3-4. Model initialization and parameter counting — passed (1.86 s)

```json
{
 "target/query": 10188837,
 "target/embed": 24294144,
 "target/rank": 19579397,
 "target/trust": 4778315,
 "target/extract": 14694724,
 "mini/query": 2725669,
 "mini/embed": 4808448,
 "mini/rank": 4848389,
 "mini/trust": 2496907,
 "mini/extract": 4809412,
 "target/base_sum": 73535417
}
```

## 5-6. Forward and backward passes (target sizes) — passed (1.22 s)

```json
{
 "query": {
  "loss": 2.5606,
  "finite_grads": true,
  "seconds": 0.09
 },
 "embed": {
  "loss": 0.0,
  "finite_grads": true,
  "seconds": 0.33
 },
 "rank": {
  "loss": 0.9239,
  "finite_grads": true,
  "seconds": 0.12
 },
 "trust": {
  "loss": 0.6554,
  "finite_grads": true,
  "seconds": 0.03
 },
 "extract": {
  "loss": 4.1371,
  "finite_grads": true,
  "seconds": 0.09
 }
}
```

## 7. Small-scale training — passed (0.0 s)

```json
{
 "embed": {
  "steps": 638,
  "minutes": 30.2,
  "stop": "time_budget",
  "final_eval": {
   "recall@5": 0.17666666666666667,
   "recall@10": 0.23333333333333334,
   "recall@100": 0.61,
   "precision@10": 0.023333333333333334,
   "mrr@10": 0.1208042328042328,
   "ndcg@10": 0.14718044287447354,
   "map@100": 0.13405791583836665,
   "num_queries": 300
  },
  "parameters": 4808448
 },
 "rank": {
  "steps": 1213,
  "minutes": 30.4,
  "stop": "time_budget",
  "final_eval": {
   "recall@5": 0.9466666666666667,
   "recall@10": 0.96,
   "precision@10": 0.09599999999999996,
   "mrr@10": 0.8655555555555554,
   "ndcg@10": 0.8891689859719709,
   "map@100": 0.8664239028944911,
   "num_queries": 150
  },
  "parameters": 4848389
 },
 "extract": {
  "steps": 2318,
  "minutes": 30.1,
  "stop": "time_budget",
  "final_eval": {
   "exact_match": 19.0,
   "f1": 21.850739647349556,
   "has_answer_em": 6.827309236947792,
   "has_answer_f1": 11.406810678473182,
   "no_answer_accuracy": 39.0728476821192,
   "num_questions": 400
  },
  "parameters": 4809412
 },
 "query": {
  "steps": 1138,
  "minutes": 8.1,
  "stop": "time_budget",
  "final_eval": {
   "intent_accuracy": 0.993,
   "temporal_accuracy": 0.992,
   "keyword_f1": 0.8133570606092326,
   "split_f1": 0.8949275362318841
  },
  "parameters": 2725669
 },
 "trust": {
  "steps": 1000,
  "minutes": 7.3,
  "stop": "max_steps",
  "final_eval": {
   "quality_accuracy": 0.965,
   "signal_macro_f1": 0.8587250412475477
  },
  "parameters": 2496907
 }
}
```

## 8. Checkpoint serialization — passed (0.36 s)

```json
{
 "query": {
  "identical_outputs": true,
  "finite": true
 },
 "embed": {
  "identical_outputs": true,
  "finite": true
 },
 "rank": {
  "identical_outputs": true,
  "finite": true
 },
 "trust": {
  "identical_outputs": true,
  "finite": true
 },
 "extract": {
  "identical_outputs": true,
  "finite": true
 }
}
```

## 9. Retrieval evaluation — passed (0.0 s)

```json
{
 "first_stage_mrr@10": {
  "bm25": 0.8684,
  "dense": 0.1471,
  "rrf": 0.4528,
  "hybrid": 0.7053,
  "dense@64d": 0.1471,
  "dense@128d": 0.1464,
  "dense@192d": 0.1471
 },
 "second_stage_mrr@10": {
  "RRF (candidate order)": 0.4995,
  "Fixed hybrid 0.5/0.5 (dense+BM25)": 0.8417,
  "BM25 only": 0.8718,
  "Dense only": 0.1399,
  "Cross-encoder rerank": 0.8749,
  "Fixed uniform weights (all signals)": 0.8563,
  "AMRA (query-conditioned, all signals)": 0.8764,
  "Learned global weights (no query conditioning)": 0.8749,
  "AMRA - semantic": 0.8752,
  "AMRA - keyword": 0.876,
  "AMRA - quality": 0.8763,
  "AMRA - evidence": 0.8762,
  "AMRA - completeness": 0.8763,
  "AMRA - intent": 0.8764,
  "AMRA - rerank": 0.8716,
  "AMRA cheap signals only": 0.8716
 },
 "significance": {
  "AMRA vs Cross-encoder rerank": {
   "mean_diff_mrr@10": 0.0014673721340388009,
   "ci95_diff": [
    -0.003936078042328041,
    0.006958669532627861
   ],
   "p_value": 0.6135386461353864
  },
  "AMRA vs Learned global weights (no query conditioning)": {
   "mean_diff_mrr@10": 0.0015302028218694883,
   "ci95_diff": [
    -0.0008257440476190477,
    0.004452414021164019
   ],
   "p_value": 0.285971402859714
  }
 },
 "extraction": {
  "exact_match": 46.70260254358629,
  "f1": 47.031204498272004,
  "has_answer_f1": 1.2148264183507884,
  "no_answer_accuracy": 92.7165685449958,
  "num_questions": 11873
 }
}
```

## 10. End-to-end search — passed (9.12 s)

```json
{
 "index": {
  "added": 300,
  "updated": 0,
  "skipped_unchanged": 0,
  "chunks": 329
 },
 "queries": {
  "When did the Normans conquer England?": [
   {
    "title": "Normans",
    "score": 1.9849,
    "answer": null,
    "weights": {
     "semantic": 0.0027000000700354576,
     "keyword": 0.9233999848365784,
     "quality": 0.0010000000474974513,
     "evidence": 0.0010000000474974513,
     "completeness": 0.0010000000474974513,
     "intent": 0.0019000000320374966,
     "rerank": 0.06889999657869339
    }
   },
   {
    "title": "Normans",
    "score": 1.909,
    "answer": null,
    "weights": {
     "semantic": 0.0027000000700354576,
     "keyword": 0.9233999848365784,
     "quality": 0.0010000000474974513,
     "evidence": 0.0010000000474974513,
     "completeness": 0.0010000000474974513,
     "intent": 0.0019000000320374966,
     "rerank": 0.06889999657869339
    }
   },
   {
    "title": "Normans",
    "score": 1.7475,
    "answer": null,
    "weights": {
     "semantic": 0.0027000000700354576,
     "keyword": 0.9233999848365784,
     "quality": 0.0010000000474974513,
     "evidence": 0.0010000000474974513,
     "completeness": 0.0010000000474974513,
     "intent": 0.0019000000320374966,
     "rerank": 0.06889999657869339
    }
   }
  ],
  "What is the main source of energy for the Amazon rainforest?": [
   {
    "title": "Steam engine",
    "score": 1.9227,
    "answer": null,
    "weights": {
     "semantic": 0.004600000102072954,
     "keyword": 0.5559999942779541,
     "quality": 0.0013000000035390258,
     "evidence": 0.0013000000035390258,
     "completeness": 0.0013000000035390258,
     "intent": 0.0024999999441206455,
     "rerank": 0.43299999833106995
    }
   },
   {
    "title": "Oxygen",
    "score": 1.4813,
    "answer": null,
    "weights": {
     "semantic": 0.004600000102072954,
     "keyword": 0.5559999942779541,
     "quality": 0.0013000000035390258,
     "evidence": 0.0013000000035390258,
     "completeness": 0.0013000000035390258,
     "intent": 0.0024999999441206455,
     "rerank": 0.43299999833106995
    }
   },
   {
    "title": "Steam engine",
    "score": 1.3267,
    "answer": null,
    "weights": {
     "semantic": 0.004600000102072954,
     "keyword": 0.5559999942779541,
     "quality": 0.0013000000035390258,
     "evidence": 0.0013000000035390258,
     "completeness": 0.0013000000035390258,
     "intent": 0.0024999999441206455,
     "rerank": 0.43299999833106995
    }
   }
  ],
  "Who designed the first computer?": [
   {
    "title": "Computational complexity theory",
    "score": 1.9349,
    "answer": null,
    "weights": {
     "semantic": 0.007799999788403511,
     "keyword": 0.6646999716758728,
     "quality": 0.00279999990016222,
     "evidence": 0.00279999990016222,
     "completeness": 0.0027000000700354576,
     "intent": 0.004800000227987766,
     "rerank": 0.314300000667572
    }
   },
   {
    "title": "Normans",
    "score": 1.6589,
    "answer": null,
    "weights": {
     "semantic": 0.007799999788403511,
     "keyword": 0.6646999716758728,
     "quality": 0.00279999990016222,
     "evidence": 0.00279999990016222,
     "completeness": 0.0027000000700354576,
     "intent": 0.004800000227987766,
     "rerank": 0.314300000667572
    }
   },
   {
    "title": "Computational complexity theory",
    "score": 1.6187,
    "answer": null,
    "weights": {
     "semantic": 0.007799999788403511,
     "keyword": 0.6646999716758728,
     "quality": 0.00279999990016222,
     "evidence": 0.00279999990016222,
     "completeness": 0.0027000000700354576,
     "intent": 0.004800000227987766,
     "rerank": 0.314300000667572
    }
   }
  ]
 }
}
```

## 11. ONNX export validation — passed (1.87 s)

```json
{
 "query": {
  "max_abs_diff": 5.7220458984375e-06,
  "valid": true,
  "size_mb": 10.36
 },
 "embed": {
  "max_abs_diff": 1.043081283569336e-07,
  "valid": true,
  "size_mb": 18.46
 },
 "rank": {
  "max_abs_diff": 7.152557373046875e-07,
  "valid": true,
  "size_mb": 18.61
 },
 "trust": {
  "max_abs_diff": 4.291534423828125e-06,
  "valid": true,
  "size_mb": 9.59
 },
 "extract": {
  "max_abs_diff": 5.0067901611328125e-06,
  "valid": true,
  "size_mb": 18.47
 }
}
```

## 12. Hugging Face compatibility — passed (0.76 s)

```json
{
 "query": {
  "class": "WebNetQueryModel",
  "auto_map": "modeling_webnet.WebNetQueryModel",
  "vocab": 16395,
  "files": [
   "LICENSE",
   "README.md",
   "config.json",
   "configuration_webnet.py",
   "evaluation_results.json",
   "model.safetensors",
   "modeling_webnet.py",
   "requirements.txt",
   "special_tokens_map.json",
   "tokenizer.json",
   "tokenizer_config.json",
   "train_summary.json",
   "training_config.json",
   "word_freq.json"
  ],
  "guard": "refused non-production checkpoint (expected)"
 },
 "embed": {
  "class": "WebNetEmbeddingModel",
  "auto_map": "modeling_webnet.WebNetEmbeddingModel",
  "vocab": 16395,
  "files": [
   "LICENSE",
   "README.md",
   "config.json",
   "configuration_webnet.py",
   "evaluation_results.json",
   "model.safetensors",
   "modeling_webnet.py",
   "requirements.txt",
   "special_tokens_map.json",
   "tokenizer.json",
   "tokenizer_config.json",
   "train_summary.json",
   "training_config.json"
  ],
  "guard": "refused non-production checkpoint (expected)"
 },
 "rank": {
  "class": "WebNetRankingModel",
  "auto_map": "modeling_webnet.WebNetRankingModel",
  "vocab": 16395,
  "files": [
   "LICENSE",
   "README.md",
   "config.json",
   "configuration_webnet.py",
   "evaluation_results.json",
   "model.safetensors",
   "modeling_webnet.py",
   "requirements.txt",
   "special_tokens_map.json",
   "tokenizer.json",
   "tokenizer_config.json",
   "train_summary.json",
   "training_config.json"
  ],
  "guard": "refused non-production checkpoint (expected)"
 },
 "trust": {
  "class": "WebNetTrustModel",
  "auto_map": "modeling_webnet.WebNetTrustModel",
  "vocab": 16395,
  "files": [
   "LICENSE",
   "README.md",
   "config.json",
   "configuration_webnet.py",
   "evaluation_results.json",
   "model.safetensors",
   "modeling_webnet.py",
   "requirements.txt",
   "special_tokens_map.json",
   "tokenizer.json",
   "tokenizer_config.json",
   "train_summary.json",
   "training_config.json"
  ],
  "guard": "refused non-production checkpoint (expected)"
 },
 "extract": {
  "class": "WebNetExtractionModel",
  "auto_map": "modeling_webnet.WebNetExtractionModel",
  "vocab": 16395,
  "files": [
   "LICENSE",
   "README.md",
   "config.json",
   "configuration_webnet.py",
   "evaluation_results.json",
   "extract_config.json",
   "model.safetensors",
   "modeling_webnet.py",
   "requirements.txt",
   "special_tokens_map.json",
   "tokenizer.json",
   "tokenizer_config.json",
   "train_summary.json",
   "training_config.json"
  ],
  "guard": "refused non-production checkpoint (expected)"
 }
}
```
