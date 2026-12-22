"""Evaluate public retrievers as *baselines only* on the same SQuAD 2.0 test protocol.

Requires `pip install sentence-transformers` and network access to the Hugging Face Hub.
These models are never used by WebNet itself. Writes benchmarks/external_baselines.json.
SPLADE/ColBERT/DPR need their own libraries; they are attempted through
sentence-transformers-compatible checkpoints where available and otherwise reported as skipped.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from webnet.evaluation.metrics import evaluate_run  # noqa: E402
from webnet.evaluation.runner import SplitData  # noqa: E402

MODELS = {
    "MiniLM-L6": ("sentence-transformers/all-MiniLM-L6-v2", "", ""),
    "BGE-small": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ", ""),
    "BGE-M3 (dense)": ("BAAI/bge-m3", "", ""),
    "DPR (NQ)": ("sentence-transformers/facebook-dpr-question_encoder-single-nq-base", "", ""),
}


def main() -> None:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        sys.exit("pip install sentence-transformers")
    data = SplitData(str(ROOT / "data/processed/squad"), "test")
    qrels = {q["id"]: {q["gold"]: 1} for q in data.queries}
    out = {"status": "run", "protocol": "SQuAD 2.0 test passages, answerable questions", "results": {}}
    for name, (mid, qp, dp) in MODELS.items():
        try:
            m = SentenceTransformer(mid)
            P = m.encode([dp + p["title"] + ". " + p["text"] for p in data.passages], normalize_embeddings=True, batch_size=64)
            Q = m.encode([qp + q["query"] for q in data.queries], normalize_embeddings=True, batch_size=128)
            S = Q @ P.T
            run = {q["id"]: [data.pid[j] for j in np.argsort(-S[i])[:100]] for i, q in enumerate(data.queries)}
            out["results"][name] = evaluate_run(run, qrels)
        except Exception as e:  # record failures honestly
            out["results"][name] = {"error": f"{type(e).__name__}: {e}"}
    out["results"]["SPLADE"] = {"skipped": "needs the SPLADE sparse encoder implementation"}
    out["results"]["ColBERT"] = {"skipped": "needs the colbert-ai late-interaction index"}
    (ROOT / "benchmarks/external_baselines.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
