"""Fill the README "Measured results" section from benchmarks/*.json (no hand-entered numbers)."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def f(x, d=3):
    return "–" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def main() -> None:
    sq = json.loads((ROOT / "benchmarks/squad_benchmark.json").read_text())
    eff_p = ROOT / "benchmarks/efficiency.json"
    eff = json.loads(eff_p.read_text()) if eff_p.exists() else {}
    tr_p = ROOT / "checkpoints/mini/training_results.json"
    tr = json.loads(tr_p.read_text()) if tr_p.exists() else {}
    L = [
        "All numbers below were produced by `webnet evaluate --dataset squad` / `webnet benchmark` on the CPU-trained "
        "`mini` checkpoints (2 CPU cores, minutes of training each). They validate the pipeline; they are not "
        "competitive results.",
        "",
    ]
    if tr:
        L += ["**Training runs**", "", "| model | params | steps | minutes | stop |", "|---|---|---|---|---|"]
        L += [
            f"| {k} | {v['parameters'] / 1e6:.2f}M | {v['steps']} | {v['wall_time_s'] / 60:.0f} | {v['stop_reason']} |"
            for k, v in tr.items()
        ] + [""]
    L += [
        f"**First-stage retrieval** — SQuAD 2.0 test (official dev) passages: {sq['corpus_passages']:,} passages, "
        f"{sq['test_queries']:,} answerable questions.",
        "",
        "| system | MRR@10 | nDCG@10 | R@10 | R@100 |",
        "|---|---|---|---|---|",
    ]
    L += [
        f"| {k} | {f(v['mrr@10'])} | {f(v['ndcg@10'])} | {f(v['recall@10'])} | {f(v['recall@100'])} |"
        for k, v in sq["first_stage"].items()
    ] + [""]
    a = sq["amra"]
    L += [
        f"**Second stage (same candidates per query: {a.get('candidate_set')}, {a['test_queries']} test queries; candidate recall "
        f"{f(a.get('candidate_recall'))}; AMRA trained on {a['train_queries']} validation queries; learned rows = mean of 3 seeds)**",
        "",
        "| system | MRR@10 | nDCG@10 | R@1 | R@5 |",
        "|---|---|---|---|---|",
    ]
    L += [
        f"| {r['system']} | {f(r['mrr@10'])} | {f(r['ndcg@10'])} | {f(r['recall@1'])} | {f(r['recall@5'])} |"
        for r in sorted(a["results"], key=lambda r: -r["mrr@10"])
    ] + [""]
    for k, v in a["significance"].items():
        L.append(
            f"- {k}: ΔMRR@10 = {v['mean_diff_mrr@10']:+.4f}, 95% CI [{v['ci95_diff'][0]:+.4f}, {v['ci95_diff'][1]:+.4f}], "
            f"p = {v['p_value']:.3g}"
        )
    L += [
        f"- Calibration (ECE): {json.dumps({k: round(v, 4) for k, v in a['calibration'].items()})}",
        f"- Early exit: {a['early_exit']['exit_rate']:.1%} of queries skip expensive signals; cascade MRR@10 "
        f"{f(a['early_exit'].get('cascade_mrr@10'))}",
        "",
    ]
    ex = sq.get("extraction")
    if ex:
        b = ex["baseline_always_no_answer"]
        L += [
            f"**Extraction** — SQuAD 2.0 test, {ex['num_questions']:,} questions: EM {ex['exact_match']:.1f}, F1 {ex['f1']:.1f} "
            f"(has-answer F1 {ex['has_answer_f1']:.1f}, no-answer accuracy {ex['no_answer_accuracy']:.1f}); "
            f"always-abstain baseline EM {b['exact_match']:.1f}, F1 {b['f1']:.1f}.",
            "",
        ]
    if eff:
        L += ["**Efficiency (CPU, 2 threads)**", "", "| operation | P50 ms | P95 ms | P99 ms |", "|---|---|---|---|"]
        L += [f"| {k} | {v['p50_ms']:.1f} | {v['p95_ms']:.1f} | {v['p99_ms']:.1f} |" for k, v in eff["latency"].items()]
        for k, v in eff.get("end_to_end", {}).items():
            if isinstance(v, dict) and "p50_ms" in v:
                L.append(f"| end-to-end {k} | {v['p50_ms']:.1f} | {v['p95_ms']:.1f} | {v['p99_ms']:.1f} |")
        L.append("")
        o = eff.get("onnx", {})
        if "embed" in o:
            e = o["embed"]
            L.append(
                f"- Embed MRR@10 (300 queries): PyTorch {f(e.get('pytorch_fp32_mrr@10'))}, ONNX FP32 "
                f"{f(e.get('onnx_fp32_mrr@10'))}, ONNX INT8 {f(e.get('onnx_int8_mrr@10'))}; size "
                f"{e['size_mb']:.1f} → {e['int8']['size_mb']:.1f} MiB"
            )
        if "rank" in o:
            r = o["rank"]["int8_eval"]
            L.append(
                f"- Rank MRR@10 (BM25 top-20, 150 queries): PyTorch {f(r.get('pytorch_fp32_mrr@10'))}, ONNX FP32 "
                f"{f(r.get('onnx_fp32_mrr@10'))}, ONNX INT8 {f(r.get('onnx_int8_mrr@10'))}"
            )
        ix = eff.get("end_to_end", {}).get("index_stats")
        if ix:
            L.append(
                f"- Index of {ix['documents']:,} documents / {ix['chunks']:,} chunks: {ix['index_bytes'] / 2**20:.1f} MiB on disk"
            )
        L.append("")
    ext = sq.get("external_baselines", {})
    if ext.get("status") == "not run":
        L += [
            f"External neural baselines (MiniLM, BGE-small, BGE-M3, SPLADE, ColBERT, DPR) were **not run**: {ext['reason']}. "
            "`scripts/run_external_baselines.py` runs them where the weights can be downloaded.",
            "",
        ]
    readme = ROOT / "README.md"
    txt = readme.read_text()
    new = re.sub(
        r"<!-- RESULTS:BEGIN -->.*<!-- RESULTS:END -->",
        "<!-- RESULTS:BEGIN -->\n" + "\n".join(L).replace("\\", "\\\\") + "\n<!-- RESULTS:END -->",
        txt,
        flags=re.S,
    )
    readme.write_text(new)
    print("README updated")


if __name__ == "__main__":
    main()
