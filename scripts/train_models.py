"""Train WebNet models sequentially (one at a time to bound memory).

Example (CPU smoke run with wall-clock budgets):
    python scripts/train_models.py --models embed rank extract query trust --preset mini \
        --profile configs/train_cpu.yaml --out checkpoints/mini
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from webnet.training.tasks import TRAIN_FUNCS
from webnet.training.trainer import TrainConfig
from webnet.utils import write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["query", "embed", "rank", "trust", "extract"])
    ap.add_argument("--preset", default="mini")
    ap.add_argument("--profile", default="configs/train_cpu.yaml")
    ap.add_argument("--data", default="data/processed/squad")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer")
    ap.add_argument("--out", default="checkpoints/mini")
    ap.add_argument("--max-steps", type=int, default=None, help="override every model's max_steps")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    profile = yaml.safe_load(Path(a.profile).read_text())
    res_path = Path(a.out) / "training_results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}  # keep earlier models' results
    for name in a.models:
        conf = {**profile.get("defaults", {}), **profile.get("models", {}).get(name, {})}
        kw = conf.pop("task_kwargs", {})
        preset = conf.pop("preset", a.preset)
        tc = TrainConfig.from_dict(conf)
        if a.max_steps is not None:
            tc.max_steps = a.max_steps
            tc.eval_steps = tc.save_steps = max(a.max_steps, 1)
        print(f"=== training {name} ({preset}) ===", flush=True)
        res = TRAIN_FUNCS[name](a.data, a.tokenizer, f"{a.out}/{name}", preset=preset, train_cfg=tc, resume=a.resume, **kw)
        results[name] = res
        print(json.dumps(res, indent=1, default=str), flush=True)
        write_json(f"{a.out}/training_results.json", results)


if __name__ == "__main__":
    main()
