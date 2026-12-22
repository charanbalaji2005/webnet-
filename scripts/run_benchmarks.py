"""Assemble WebNet-Base from a training run, evaluate everything, train AMRA, benchmark.

python scripts/run_benchmarks.py --run checkpoints/mini --base checkpoints/base
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from webnet.evaluation import runner  # noqa: E402
from webnet.utils import write_json  # noqa: E402


def recalibrate_rank(rank_dir: Path, data_dir: Path, n: int = 300) -> dict:
    """Fit the ranker's temperature/bias on validation BM25 candidates and save them into the checkpoint."""
    from webnet.models.rank import Reranker
    from webnet.training.collators import rank_features

    val = runner.SplitData(str(data_dir), "validation")
    rr = Reranker.from_pretrained(rank_dir)
    logits, labels = [], []
    rng = np.random.default_rng(0)
    for qi in rng.choice(len(val.queries), min(n, len(val.queries)), replace=False):
        q = val.queries[int(qi)]
        hits = val.bm25.search(q["query"], 20)
        if not hits:
            continue
        idx = [i for i, _ in hits]
        texts = [val.passages[i]["text"] for i in idx]
        f, fm = rank_features([s for _, s in hits], texts)
        out = rr.score(q["query"], texts, [val.passages[i]["title"] for i in idx], f, fm)
        logits += out["logits"].tolist()
        labels += [float(val.pid[i] == q["gold"]) for i in idx]
    t, b = rr.calibrate(np.asarray(logits), np.asarray(labels))
    rr.model.save_pretrained(str(rank_dir))
    from webnet.evaluation.metrics import expected_calibration_error

    probs = 1 / (1 + np.exp(-(np.asarray(logits) / t + b)))
    return {
        "temperature": t,
        "bias": b,
        "pairs": len(labels),
        "ece_after": expected_calibration_error(probs, np.asarray(labels)),
        "ece_before": expected_calibration_error(1 / (1 + np.exp(-np.asarray(logits))), np.asarray(labels)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="checkpoints/mini")
    ap.add_argument("--base", default="checkpoints/base")
    ap.add_argument("--data", default="data/processed/squad")
    ap.add_argument("--out", default="benchmarks")
    ap.add_argument("--rerank-queries", type=int, default=800)
    ap.add_argument("--amra-train-queries", type=int, default=800)
    ap.add_argument("--extract-questions", type=int, default=None)
    ap.add_argument("--skip-efficiency", action="store_true")
    a = ap.parse_args()
    run, base, out = ROOT / a.run, ROOT / a.base, ROOT / a.out
    base.mkdir(parents=True, exist_ok=True)
    for name in ("query", "embed", "rank", "trust", "extract"):
        if (run / name / "final").exists():
            shutil.copytree(run / name / "final", base / name, dirs_exist_ok=True)
    calib = recalibrate_rank(base / "rank", ROOT / a.data)
    print("rank calibration", calib, flush=True)
    rep = runner.run_all_squad(
        str(base),
        str(ROOT / a.data),
        str(out),
        rerank_queries=a.rerank_queries,
        amra_train_queries=a.amra_train_queries,
        extract_questions=a.extract_questions,
    )
    shutil.copytree(out / "amra_model", base / "amra", dirs_exist_ok=True)
    write_json(
        base / "webnet_pipeline.json",
        {"components": ["query", "embed", "rank", "trust", "extract", "amra"], "default_mode": "amra"},
    )
    rep["rank_calibration"] = calib
    write_json(out / "squad_benchmark.json", rep)
    hw = f"{platform.processor() or platform.machine()}, {torch.get_num_threads()} CPU threads, no GPU"
    tr = json.loads((run / "training_results.json").read_text())
    fs = rep["first_stage"]
    amra_rows = {r["system"]: r for r in rep["amra"]["results"]}
    per_model = {
        "embed": {
            "metrics": {k: fs["dense"][k] for k in ("mrr@10", "ndcg@10", "recall@10", "recall@100")},
            "baselines": {"BM25": {k: fs["bm25"][k] for k in ("mrr@10", "recall@10")}},
            "test_set": f"SQuAD 2.0 dev passages ({rep['corpus_passages']}) / {rep['test_queries']} answerable questions",
        },
        "rank": {
            "metrics": {k: amra_rows.get("Cross-encoder rerank", {}).get(k) for k in ("mrr@10", "ndcg@10", "recall@1")},
            "baselines": {"RRF order": {"mrr@10": amra_rows["RRF (candidate order)"]["mrr@10"]}},
            "calibration": calib,
            "test_set": "rerank top-20 RRF candidates, SQuAD 2.0 test questions",
        },
        "extract": {
            "metrics": {k: rep["extraction"][k] for k in ("exact_match", "f1", "has_answer_f1", "no_answer_accuracy")},
            "baselines": {
                "always abstain": {k: rep["extraction"]["baseline_always_no_answer"][k] for k in ("exact_match", "f1")}
            },
            "test_set": f"SQuAD 2.0 dev ({rep['extraction']['num_questions']} questions)",
        }
        if rep.get("extraction")
        else {},
        "query": {"metrics": tr.get("query", {}).get("final_eval", {}), "test_set": "SQuAD 2.0 validation split (weak labels)"},
        "trust": {
            "metrics": tr.get("trust", {}).get("final_eval", {}),
            "test_set": "validation passages with programmatic corruptions (weak labels)",
        },
    }
    for name, ev in per_model.items():
        if not (base / name).exists():
            continue
        ev.update(
            {
                "production_ready": False,
                "reason": "CPU smoke-scale training of the mini configuration",
                "parameters": tr.get(name, {}).get("parameters"),
                "hardware": hw,
                "datasets": ["rajpurkar/squad_v2"],
                "training": {k: tr.get(name, {}).get(k) for k in ("steps", "stop_reason", "wall_time_s")},
            }
        )
        write_json(base / name / "evaluation_results.json", ev)
    write_json(
        base / "evaluation_results.json",
        {
            "production_ready": False,
            "reason": "components are smoke-scale",
            "metrics": {r["system"]: r["mrr@10"] for r in rep["amra"]["results"]},
            "hardware": hw,
            "datasets": ["rajpurkar/squad_v2"],
        },
    )
    if not a.skip_efficiency:
        runner.run_efficiency(str(base), str(ROOT / a.data), str(out))
    print("done", flush=True)


if __name__ == "__main__":
    main()
