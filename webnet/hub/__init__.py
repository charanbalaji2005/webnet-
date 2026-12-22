"""Hugging Face Hub packaging and publishing.

Authentication comes from the environment (``HF_TOKEN``) or the cached login created
by ``hf auth login``. Tokens are never written to disk by WebNet.

Publishing guard: a checkpoint is publishable as a regular model only if its
``evaluation_results.json`` says ``"production_ready": true``. Smoke-test / mini
checkpoints can only be pushed with ``experimental=True``, which forces a private repo
and an "EXPERIMENTAL — NOT A PRODUCTION MODEL" banner in the model card.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from ..models import WebNetConfig
from ..models.modeling_webnet import TASK_TO_CLASS
from ..utils import read_json, write_json
from .model_card import render_model_card

PKG = Path(__file__).resolve().parents[1]
REPO_NAMES = {
    "query": "WebNet-Query",
    "embed": "WebNet-Embed",
    "rank": "WebNet-Rank",
    "trust": "WebNet-Trust",
    "extract": "WebNet-Extract",
    "base": "WebNet-Base",
    "embed-onnx": "WebNet-Embed-ONNX",
    "rank-int8": "WebNet-Rank-INT8",
}
REQUIREMENTS = "torch>=2.2\ntransformers>=4.44\nsafetensors>=0.4\ntokenizers>=0.19\n"


class PublishError(RuntimeError):
    pass


def _git_revision() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PKG, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def check_publishable(model_dir: Path, experimental: bool) -> dict:
    ev_path = model_dir / "evaluation_results.json"
    if not ev_path.exists():
        raise PublishError(f"{ev_path} missing: evaluate the checkpoint before publishing (webnet evaluate).")
    ev = read_json(ev_path)
    if not ev.get("production_ready", False) and not experimental:
        raise PublishError(
            "checkpoint is not marked production_ready (smoke-test/mini or below quality bar). "
            "Train and evaluate a full model, or pass --experimental to push a private, clearly "
            "labelled experimental repo."
        )
    return ev


def prepare_model_repo(model_dir: str | Path, out_dir: str | Path, repo_id: str, experimental: bool = False) -> Path:
    """Assemble a Hub-ready folder for a single task model."""
    src, out = Path(model_dir), Path(out_dir)
    ev = check_publishable(src, experimental)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in (
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "extract_config.json",
        "training_config.json",
        "train_summary.json",
        "word_freq.json",
        "evaluation_results.json",
    ):
        if (src / f).exists():
            shutil.copy2(src / f, out / f)
    if not (out / "special_tokens_map.json").exists() and (src / "tokenizer.json").exists():
        from ..tokenizer import load_tokenizer, save_tokenizer_files

        save_tokenizer_files(load_tokenizer(src), out)
    cfg = WebNetConfig.from_pretrained(str(src))
    cls = TASK_TO_CLASS[cfg.task].__name__
    from ..models.configuration_webnet import TASK_CONFIG_CLASSES

    cfg_cls = TASK_CONFIG_CLASSES[cfg.task].__name__
    cfg.auto_map = {"AutoConfig": f"configuration_webnet.{cfg_cls}", "AutoModel": f"modeling_webnet.{cls}"}
    cfg.architectures = [cls]
    cfg.save_pretrained(str(out))
    for f in ("configuration_webnet.py", "modeling_webnet.py"):
        shutil.copy2(PKG / "models" / f, out / f)
    shutil.copy2(PKG.parent / "LICENSE", out / "LICENSE")
    (out / "requirements.txt").write_text(REQUIREMENTS)
    (out / "README.md").write_text(render_model_card(out, repo_id, ev, experimental))
    return out


def prepare_base_repo(base_dir: str | Path, out_dir: str | Path, repo_id: str, experimental: bool = False) -> Path:
    src, out = Path(base_dir), Path(out_dir)
    ev = check_publishable(src, experimental)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out)
    shutil.copy2(PKG.parent / "LICENSE", out / "LICENSE")
    (out / "requirements.txt").write_text(REQUIREMENTS + "webnet\nfaiss-cpu\ntantivy\n")
    (out / "README.md").write_text(render_model_card(out, repo_id, ev, experimental, base=True))
    return out


def prepare_onnx_repo(
    onnx_path: str | Path,
    tokenizer_dir: str | Path,
    out_dir: str | Path,
    repo_id: str,
    eval_results: dict,
    experimental: bool = False,
) -> Path:
    out = Path(out_dir)
    if not eval_results.get("production_ready", False) and not experimental:
        raise PublishError("ONNX/quantised artefact is not marked production_ready")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copy2(onnx_path, out / Path(onnx_path).name)
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "config.json"):
        if (Path(tokenizer_dir) / f).exists():
            shutil.copy2(Path(tokenizer_dir) / f, out / f)
    write_json(out / "evaluation_results.json", eval_results)
    shutil.copy2(PKG.parent / "LICENSE", out / "LICENSE")
    (out / "requirements.txt").write_text("onnxruntime>=1.17\ntokenizers>=0.19\nnumpy\n")
    (out / "README.md").write_text(render_model_card(out, repo_id, eval_results, experimental, onnx=True))
    return out


def push_folder(
    folder: str | Path, repo_id: str, private: bool = False, commit_message: str | None = None, revision: str | None = None
) -> dict:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")  # None => cached `hf auth login` credentials
    api = HfApi(token=token)
    api.create_repo(repo_id, private=private, exist_ok=True)
    git = _git_revision()
    msg = commit_message or f"WebNet upload ({datetime.now(timezone.utc).date()})" + (f" from {git[:10]}" if git else "")
    info = api.upload_folder(folder_path=str(folder), repo_id=repo_id, commit_message=msg, revision=revision)
    rec = {
        "repo_id": repo_id,
        "commit": getattr(info, "oid", None),
        "url": str(getattr(info, "commit_url", info)),
        "source_git_revision": git,
        "time": datetime.now(timezone.utc).isoformat(),
        "private": private,
    }
    log = PKG.parent / "hub_publish_log.json"
    hist = json.loads(log.read_text()) if log.exists() else []
    hist.append(rec)
    log.write_text(json.dumps(hist, indent=2))
    return rec
