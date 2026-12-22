"""Generate LaTeX tables and macros for the paper from benchmarks/*.json (no hand-entered numbers)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "benchmarks"
OUT = ROOT / "research" / "paper" / "generated"


def esc(s: str) -> str:
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")


def f(x, d=3):
    return "--" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def table(label: str, caption: str, header: list[str], rows: list[list], wide: bool = False) -> str:
    env = "table*" if wide else "table"
    cols = "l" + "r" * (len(header) - 1)
    lines = [
        rf"\begin{{{env}}}[t]\centering\small",
        rf"\caption{{{caption}}}\label{{{label}}}",
        rf"\begin{{tabular}}{{{cols}}}\toprule",
        " & ".join(header) + r" \\\midrule",
    ]
    lines += [" & ".join(esc(c) if isinstance(c, str) else f(c) for c in r) + r" \\" for r in rows]
    lines += [r"\bottomrule\end{tabular}", rf"\end{{{env}}}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sq = json.loads((B / "squad_benchmark.json").read_text())
    eff = json.loads((B / "efficiency.json").read_text()) if (B / "efficiency.json").exists() else {}
    tr = (
        json.loads((ROOT / "checkpoints" / "mini" / "training_results.json").read_text())
        if (ROOT / "checkpoints" / "mini" / "training_results.json").exists()
        else {}
    )
    fs, amra = sq["first_stage"], sq["amra"]
    rows = amra["results"]
    second = sorted(rows, key=lambda r: -r["mrr@10"])
    best = next(r for r in second if not r["system"].startswith(("AMRA", "Learned")))
    best_all = next(r for r in second if not r["system"].startswith(("AMRA -", "AMRA cheap")))  # main systems only
    sig = amra["significance"]
    key = next((k for k in sig if "Learned" not in k), None)
    s = sig[key] if key else None
    amra_row = next(r for r in rows if r["system"].startswith("AMRA (query"))
    if s and s["p_value"] < 0.05 and s["mean_diff_mrr@10"] > 0:
        claim = (
            f"AMRA improves MRR@10 over the best baseline by {s['mean_diff_mrr@10']:.3f} "
            f"(paired permutation test p={s['p_value']:.3g})."
        )
    else:
        claim = (
            f"AMRA (MRR@10 {amra_row['mrr@10']:.3f}) does not significantly outperform the best baseline "
            f"({best['system']}, {best['mrr@10']:.3f}; p={s['p_value']:.3g})."
            if s
            else ""
        )
    qi = sig.get("AMRA vs Learned global weights (no query conditioning)")
    abl = ""
    if qi:
        abl = (
            f"Query conditioning changes MRR@10 by {qi['mean_diff_mrr@10']:+.3f} relative to query-independent "
            f"learned weights (95\\% CI {qi['ci95_diff'][0]:+.3f} to {qi['ci95_diff'][1]:+.3f}, p={qi['p_value']:.3g})."
        )
    emb_params = next((m["parameters"] for m in eff.get("models", []) if m["model"] == "WebNet-Embed"), None)
    cont = None
    ps = ROOT / "data" / "processed" / "squad" / "prepare_stats.json"
    if ps.exists():
        iso = json.loads(ps.read_text())["test_isolation"]
        c = iso["passage_contamination_13gram"]
        cont = (f"No article titles are shared between training and test; {c['contaminated_items']} of "
                f"{c['test_items']:,} test passages ({100 * c['contamination_rate']:.1f}%) share at least one 13-gram with "
                f"training passages ({len(iso['shared_article_titles'])} shared titles).")
    macros = {
        "NumTestQueries": f"{sq['test_queries']:,}",
        "NumPassages": f"{sq['corpus_passages']:,}",
        "DenseMRR": f(fs["dense"]["mrr@10"]),
        "BMMRR": f(fs["bm25"]["mrr@10"]),
        "BestSecondMRR": f(best_all["mrr@10"]),
        "BestSecondName": esc(best_all["system"]),
        "AmraClaim": esc(claim).replace("\\\\", "\\"),
        "AblationSentence": abl,
        "EmbedParams": f"{emb_params / 1e6:.1f}M" if emb_params else "--",
        "CandDepth": str(amra["candidate_depth"]),
        "CandRecall": f(amra.get("candidate_recall")),
        "NumRerankQueries": f"{amra['test_queries']:,}",
        "NumAmraTrain": f"{amra['train_queries']:,}",
        "ContaminationSentence": esc(cont)
        if cont
        else "A 13-gram overlap check between training and test passages is reported in data/processed/squad/prepare\\_stats.json.",
        "TrainingDescription": esc(
            "; ".join(
                f"{k}: {v.get('steps')} steps in {v.get('wall_time_s', 0) / 60:.0f} min "
                f"({v.get('parameters', 0) / 1e6:.1f}M params, stop: {v.get('stop_reason')})"
                for k, v in tr.items()
            )
        )
        + ". All models were trained on 2 CPU cores with "
        "AdamW, warmup and cosine decay (configs/train\\_cpu.yaml).",
    }
    (OUT / "macros.tex").write_text("\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()) + "\n")
    models = eff.get("models", [])
    (OUT / "models.tex").write_text(
        table(
            "tab:models",
            "Evaluated checkpoints (mini configurations).",
            ["Model", "Parameters", "Size (MiB)"],
            [[m["model"], f"{m['parameters']:,}", m["size_mb"]] for m in models],
        )
    )
    (OUT / "first_stage.tex").write_text(
        table(
            "tab:first",
            "First-stage retrieval on SQuAD 2.0 test passages (all answerable test questions).",
            ["System", "MRR@10", "nDCG@10", "R@10", "R@100"],
            [[k, v["mrr@10"], v["ndcg@10"], v["recall@10"], v["recall@100"]] for k, v in fs.items()],
        )
    )
    (OUT / "second_stage.tex").write_text(
        table(
            "tab:second",
            "Second stage on identical candidate sets (BM25@20 union dense@20): baselines, AMRA and ablations (learned rows: mean of 3 seeds).",
            ["System", "MRR@10", "nDCG@10", "R@1", "R@5"],
            [[r["system"], r["mrr@10"], r["ndcg@10"], r["recall@1"], r["recall@5"]] for r in second],
            wide=True,
        )
    )
    ex = sq.get("extraction") or {}
    (OUT / "extraction.tex").write_text(
        table(
            "tab:extract",
            "Extractive QA on the SQuAD 2.0 test set.",
            ["System", "EM", "F1", "HasAns F1", "NoAns acc."],
            [
                ["WebNet-Extract"] + [f(ex.get(k), 1) for k in ("exact_match", "f1", "has_answer_f1", "no_answer_accuracy")],
                ["Always abstain", f(ex["baseline_always_no_answer"]["exact_match"], 1), f(ex["baseline_always_no_answer"]["f1"], 1), "0.0", "100.0"],
            ],
        )
        if ex
        else ""
    )
    lat = eff.get("latency", {})
    (OUT / "efficiency.tex").write_text(
        table(
            "tab:eff",
            f"CPU latency ({eff.get('torch_threads', '?')} threads), milliseconds.",
            ["Operation", "P50", "P95", "P99"],
            [[k, v["p50_ms"], v["p95_ms"], v["p99_ms"]] for k, v in lat.items()],
        )
        if lat
        else ""
    )
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
