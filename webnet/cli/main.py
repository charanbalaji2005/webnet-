"""WebNet command-line interface (Typer + Rich)."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(help="WebNet: neural web search models trained from scratch.", no_args_is_help=True)
train_app = typer.Typer(help="Train WebNet models (sequentially, to bound GPU memory).", no_args_is_help=True)
tok_app = typer.Typer(help="Tokenizer utilities.", no_args_is_help=True)
data_app = typer.Typer(help="Dataset preparation.", no_args_is_help=True)
app.add_typer(train_app, name="train")
app.add_typer(tok_app, name="tokenizer")
app.add_typer(data_app, name="dataset")
console = Console()
ROOT = Path.cwd()
PROFILES = {
    "cpu": "configs/train_cpu.yaml",
    "gpu6": "configs/train_gpu_6gb.yaml",
    "gpu12": "configs/train_gpu_12gb.yaml",
    "gpu24": "configs/train_gpu_24gb.yaml",
    "cloud": "configs/train_cloud.yaml",
}


def _auto_profile() -> str:
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    return "gpu6" if gb < 9 else "gpu12" if gb < 18 else "gpu24" if gb < 40 else "cloud"


@app.command()
def doctor() -> None:
    """Check the environment and recommend a training profile."""
    import torch

    t = Table(title="WebNet doctor")
    t.add_column("check")
    t.add_column("result")
    t.add_row("python", sys.version.split()[0])
    t.add_row("platform", f"{platform.system()} {platform.release()} ({platform.machine()})")
    t.add_row("torch", torch.__version__)
    t.add_row("cuda available", str(torch.cuda.is_available()))
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        t.add_row("gpu", f"{p.name} ({p.total_memory / 2**30:.1f} GiB), bf16={torch.cuda.is_bf16_supported()}")
    t.add_row("cpu threads", str(os.cpu_count()))
    try:
        with open("/proc/meminfo") as f:
            t.add_row("ram", f"{int(f.readline().split()[1]) / 2**20:.1f} GiB")
    except OSError:
        pass
    for mod in (
        "transformers",
        "tokenizers",
        "safetensors",
        "faiss",
        "hnswlib",
        "tantivy",
        "onnxruntime",
        "onnx",
        "fastapi",
        "huggingface_hub",
        "tensorboard",
    ):
        try:
            m = __import__(mod)
            t.add_row(mod, getattr(m, "__version__", "installed"))
        except ImportError:
            t.add_row(mod, "[red]missing[/red]")
    t.add_row("go (crawler)", shutil.which("go") or "[yellow]not found[/yellow]")
    t.add_row("crawler binary", str(_crawler_bin()) if _crawler_bin().exists() else "[yellow]not built[/yellow]")
    t.add_row("HF auth", "HF_TOKEN set" if os.environ.get("HF_TOKEN") else "use `hf auth login` before pushing")
    t.add_row("recommended profile", f"{_auto_profile()} -> {PROFILES[_auto_profile()]}")
    console.print(t)


@tok_app.command("train")
def tokenizer_train(
    data: Path = typer.Option(Path("data/processed/squad"), help="folder with *.passages.jsonl / *.qa.jsonl"),
    out: Path = typer.Option(Path("checkpoints/tokenizer")),
    vocab_size: int = 16384,
    extra_text: list[Path] = typer.Option([], help="additional .txt/.jsonl corpora"),
) -> None:
    """Train the byte-level BPE tokenizer (training splits only)."""
    from ..datasets.builders import read_jsonl
    from ..tokenizer import compression_stats, train_tokenizer

    texts = [p["text"] for p in read_jsonl(data / "train.passages.jsonl")]
    texts += [r["question"] for r in read_jsonl(data / "train.qa.jsonl")]
    for f in extra_text:
        texts += [json.loads(x).get("text", "") for x in open(f)] if f.suffix == ".jsonl" else f.read_text().splitlines()
    tok = train_tokenizer(texts, out, vocab_size=vocab_size)
    test = (
        [p["text"] for p in read_jsonl(data / "test.passages.jsonl")] if (data / "test.passages.jsonl").exists() else texts[:1000]
    )
    console.print({"vocab_size": len(tok), **compression_stats(tok, test)})


@data_app.command("prepare")
def dataset_prepare(raw: Path = Path("data/raw/squad2"), out: Path = Path("data/processed/squad")) -> None:
    """Download SQuAD 2.0 (resumable), split by article, deduplicate, check contamination, mine hard negatives."""
    from ..datasets.builders import prepare_squad
    from ..datasets.download import download, record_version
    from ..datasets.registry import REGISTRY

    spec = REGISTRY["squad_v2"]
    files = [download(spec.urls["train"], raw / "train-v2.0.json"), download(spec.urls["dev"], raw / "dev-v2.0.json")]
    record_version("data/manifest.json", "squad_v2", files, spec.source, spec.license)
    st = prepare_squad(files[0], files[1], out)
    console.print_json(
        json.dumps(
            {
                "splits": st["splits"],
                "test_isolation": {
                    "shared_titles": st["test_isolation"]["shared_article_titles"],
                    "contamination": {
                        k: v for k, v in st["test_isolation"]["passage_contamination_13gram"].items() if k != "examples"
                    },
                },
            }
        )
    )


@data_app.command("list")
def dataset_list() -> None:
    """Show supported datasets with licence notes."""
    from ..datasets.registry import REGISTRY

    t = Table("name", "tasks", "license", "redistribution")
    for s in REGISTRY.values():
        t.add_row(s.name, ",".join(s.tasks), s.license, s.redistribution)
    console.print(t)


def _train(models: list[str], profile: str | None, preset: str, out: Path, resume: bool, max_steps: int | None) -> None:
    import yaml

    from ..training.tasks import TRAIN_FUNCS
    from ..training.trainer import TrainConfig

    prof = yaml.safe_load(Path(PROFILES.get(profile or _auto_profile(), profile or "")).read_text())
    results = {}
    for name in models:  # sequential on purpose: one model in GPU memory at a time
        conf = {**prof.get("defaults", {}), **prof.get("models", {}).get(name, {})}
        kw = conf.pop("task_kwargs", {})
        model_preset = conf.pop("preset", preset)
        tc = TrainConfig.from_dict(conf)
        tc.rich_progress = True
        if max_steps:
            tc.max_steps = max_steps
        console.rule(f"training {name} ({model_preset})")
        results[name] = TRAIN_FUNCS[name](
            "data/processed/squad",
            "checkpoints/tokenizer",
            str(out / name),
            preset=model_preset,
            train_cfg=tc,
            resume=resume,
            **kw,
        )
        console.print_json(json.dumps(results[name], default=str))
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _make_train_cmd(name: str):
    def cmd(
        profile: str = typer.Option(None, help="cpu|gpu6|gpu12|gpu24|cloud or a yaml path"),
        preset: str = typer.Option("target", help="target (spec sizes) or mini"),
        out: Path = typer.Option(Path("checkpoints/run")),
        resume: bool = False,
        max_steps: int = typer.Option(None),
    ) -> None:
        _train([name], profile, preset, out, resume, max_steps)

    cmd.__doc__ = f"Train WebNet-{name.capitalize()}."
    return cmd


for _n in ("query", "embed", "rank", "trust", "extract"):
    train_app.command(_n)(_make_train_cmd(_n))


@train_app.command("all")
def train_all(
    profile: str = typer.Option(None),
    preset: str = "target",
    out: Path = Path("checkpoints/run"),
    resume: bool = False,
    max_steps: int = typer.Option(None),
) -> None:
    """Train all five models one after another, then assemble WebNet-Base."""
    _train(["query", "embed", "rank", "trust", "extract"], profile, preset, out, resume, max_steps)
    assemble(out, out / "base")


@app.command()
def assemble(run_dir: Path = Path("checkpoints/run"), out: Path = Path("checkpoints/base")) -> None:
    """Assemble WebNet-Base (sub-models + AMRA) from a training run folder."""
    out.mkdir(parents=True, exist_ok=True)
    for name in ("query", "embed", "rank", "trust", "extract"):
        src = run_dir / name / "final"
        if src.exists():
            shutil.copytree(src, out / name, dirs_exist_ok=True)
    if (run_dir / "amra").exists():
        shutil.copytree(run_dir / "amra", out / "amra", dirs_exist_ok=True)
    (out / "webnet_pipeline.json").write_text(json.dumps({"components": sorted(p.name for p in out.iterdir() if p.is_dir())}))
    console.print(f"assembled {out}")


def _crawler_bin() -> Path:
    return ROOT / "crawler" / ("webnet-crawler.exe" if os.name == "nt" else "webnet-crawler")


@app.command()
def crawl(
    url: list[str] = typer.Argument(..., help="seed URLs"),
    out: Path = Path("data/crawl/pages.jsonl"),
    max_pages: int = 200,
    max_depth: int = 2,
    same_host: bool = True,
    rate: float = 1.0,
    index_after: bool = typer.Option(False, "--index", help="index the crawl output"),
    index_dir: Path = Path("webnet_index"),
    model: str = "checkpoints/base",
) -> None:
    """Crawl seed URLs with the Go crawler (robots.txt, rate limits, SSRF protection)."""
    binary = _crawler_bin()
    if not binary.exists():
        if not shutil.which("go"):
            raise typer.Exit("Go toolchain not found; install Go 1.22+ or build crawler/ manually")
        subprocess.run(["go", "build", "-o", str(binary), "."], cwd=ROOT / "crawler", check=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(binary),
        "-out",
        str(out),
        "-max-pages",
        str(max_pages),
        "-max-depth",
        str(max_depth),
        "-rate",
        str(rate),
        "-state",
        str(out.with_suffix(".state.json")),
    ]
    if same_host:
        cmd.append("-same-host")
    subprocess.run(cmd + list(url), check=True)
    if index_after:
        index(out, index_dir, model)


@app.command()
def index(path: Path, index_dir: Path = Path("webnet_index"), model: str = "checkpoints/base") -> None:
    """Index a folder of documents or a crawler JSONL file."""
    from ..inference.engine import WebNet

    eng = WebNet.from_pretrained(model, index_dir=str(index_dir))
    console.print(eng.index(path))


@app.command()
def search(
    query: str,
    top_k: int = typer.Option(10, "--top-k"),
    mode: str = "auto",
    index_dir: Path = Path("webnet_index"),
    model: str = "checkpoints/base",
    as_json: bool = False,
    live: bool = typer.Option(False, "--live"),
) -> None:
    """Search an index or use --live for internet results."""
    from ..inference.engine import WebNet
    from ..inference.providers import LiveSearchError

    eng = WebNet.from_pretrained(model, index_dir=str(index_dir))
    try:
        res = eng.search(query, top_k=top_k, mode=mode, live=live)
    except LiveSearchError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if as_json:
        console.print_json(json.dumps([r.to_dict() for r in res], default=str))
        return
    t = Table(title=f"{query!r} ({mode})")
    for c in ("#", "score", "title", "url", "evidence", "quality"):
        t.add_column(c, overflow="fold")
    for i, r in enumerate(res, 1):
        ev = (r.evidence or {}).get("answer") or ""
        t.add_row(
            str(i),
            f"{r.relevance_score:.3f}",
            r.title[:60],
            str(r.url)[:60],
            ev[:60],
            f"{r.source_quality:.2f}" if r.source_quality is not None else "-",
        )
    console.print(t)


@app.command()
def evaluate(
    dataset: str = typer.Option("squad", help="squad | beir"),
    subset: str = "scifact",
    run_dir: Path = Path("checkpoints/base"),
    out: Path = Path("benchmarks"),
) -> None:
    """Evaluate retrieval / reranking / extraction and write JSON + CSV reports."""
    from ..evaluation import runner

    if dataset == "squad":
        res = runner.run_all_squad(str(run_dir), "data/processed/squad", str(out))
    elif dataset == "beir":
        res = runner.evaluate_beir(str(run_dir), subset, str(out))
    else:
        raise typer.BadParameter("dataset must be squad or beir")
    console.print_json(json.dumps(res, default=str)[:20000])


@app.command()
def benchmark(run_dir: Path = Path("checkpoints/base"), out: Path = Path("benchmarks")) -> None:
    """Latency / throughput / memory / size benchmarks (+ ONNX and INT8 accuracy deltas)."""
    from ..evaluation import runner

    console.print_json(json.dumps(runner.run_efficiency(str(run_dir), "data/processed/squad", str(out)), default=str))


@app.command()
def export(
    model_dir: Path = typer.Option(Path("checkpoints/base/embed"), "--model-dir"),
    format: str = typer.Option("onnx", "--format"),
    out: Path = Path("exports/model.onnx"),
) -> None:
    """Export a model (ONNX), validated against PyTorch with ONNX Runtime."""
    if format != "onnx":
        raise typer.BadParameter("only onnx is supported")
    from ..optimization.onnx_export import export_onnx

    console.print(export_onnx(model_dir, out))


@app.command()
def quantize(
    onnx_path: Path = typer.Option(Path("exports/model.onnx"), "--onnx"),
    precision: str = typer.Option("int8", "--precision"),
    out: Path = typer.Option(None),
) -> None:
    """Quantize an exported ONNX model (int8 dynamic, or int4 weight-only)."""
    from ..quantization import quantize_onnx_int4, quantize_onnx_int8

    out = out or onnx_path.with_name(f"{onnx_path.stem}_{precision}.onnx")
    fn = {"int8": quantize_onnx_int8, "int4": quantize_onnx_int4}.get(precision)
    if fn is None:
        raise typer.BadParameter("precision must be int8 or int4")
    console.print(fn(onnx_path, out))


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, model: str = "checkpoints/base", index_dir: str = "webnet_index") -> None:
    """Start the REST API (OpenAPI docs at /docs)."""
    import uvicorn

    os.environ.setdefault("WEBNET_MODEL_DIR", model)
    os.environ.setdefault("WEBNET_INDEX_DIR", index_dir)
    from ..api.server import create_app

    uvicorn.run(create_app(), host=host, port=port)


@app.command()
def push(
    model: str = typer.Option(..., help="query|embed|rank|trust|extract|base|embed-onnx|rank-int8|all"),
    repo: str = typer.Option(None, help="full repo id, e.g. USERNAME/WebNet-Embed"),
    username: str = typer.Option(None),
    run_dir: Path = Path("checkpoints/base"),
    experimental: bool = typer.Option(False, help="allow non-production checkpoints (private, labelled)"),
    private: bool = False,
    dry_run: bool = False,
) -> None:
    """Publish to the Hugging Face Hub (auth: HF_TOKEN or `hf auth login`)."""
    from .. import hub

    targets = list(hub.REPO_NAMES) if model == "all" else [model]
    if model == "all" and not username:
        raise typer.BadParameter("--username is required with --model all")
    for t in targets:
        repo_id = repo if (repo and model != "all") else f"{username}/{hub.REPO_NAMES[t]}"
        stage = Path("hub_staging") / hub.REPO_NAMES[t]
        try:
            if t == "base":
                folder = hub.prepare_base_repo(run_dir, stage, repo_id, experimental)
            elif t in ("embed-onnx", "rank-int8"):
                art = Path("exports") / ("embed.onnx" if t == "embed-onnx" else "rank_int8.onnx")
                ev_file = art.with_suffix(".eval.json")
                if not art.exists() or not ev_file.exists():
                    console.print(f"[yellow]skip {t}: run `webnet benchmark` to create {art} and {ev_file}[/yellow]")
                    continue
                folder = hub.prepare_onnx_repo(
                    art,
                    run_dir / ("embed" if t == "embed-onnx" else "rank"),
                    stage,
                    repo_id,
                    json.loads(ev_file.read_text()),
                    experimental,
                )
            else:
                folder = hub.prepare_model_repo(run_dir / t, stage, repo_id, experimental)
        except hub.PublishError as e:
            console.print(f"[red]{t}: {e}[/red]")
            continue
        if dry_run:
            console.print(f"[green]{t}: staged at {folder} (dry run)[/green]")
            continue
        console.print(hub.push_folder(folder, repo_id, private=private or experimental))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
