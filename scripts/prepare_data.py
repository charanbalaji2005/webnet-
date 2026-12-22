"""Prepare SQuAD 2.0 splits and train the WebNet tokenizer.

Usage: python scripts/prepare_data.py [--raw data/raw/squad2] [--out data/processed/squad] [--tok checkpoints/tokenizer]
"""

from __future__ import annotations

import argparse
import json
import time

from webnet.datasets.builders import prepare_squad
from webnet.datasets.download import download, record_version
from webnet.datasets.loaders import load_squad, squad_passages
from webnet.datasets.registry import REGISTRY
from webnet.tokenizer import compression_stats, train_tokenizer
from webnet.utils import write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/squad2")
    ap.add_argument("--out", default="data/processed/squad")
    ap.add_argument("--tok", default="checkpoints/tokenizer")
    ap.add_argument("--vocab-size", type=int, default=16384)
    a = ap.parse_args()
    spec = REGISTRY["squad_v2"]
    files = [download(spec.urls["train"], f"{a.raw}/train-v2.0.json"), download(spec.urls["dev"], f"{a.raw}/dev-v2.0.json")]
    record_version("data/manifest.json", "squad_v2", files, spec.urls["train"], spec.license)
    t = time.time()
    st = prepare_squad(files[0], files[1], a.out)
    print(json.dumps(st["splits"], indent=1), flush=True)
    iso = st["test_isolation"]
    print("shared titles:", iso["shared_article_titles"], flush=True)
    print({k: v for k, v in iso["passage_contamination_13gram"].items() if k != "examples"}, flush=True)
    print(f"prepare: {time.time() - t:.0f}s", flush=True)
    train = load_squad(files[0])  # tokenizer sees training-file text only (dev = test is excluded)
    passages = list(squad_passages(train).values())
    texts = [p["text"] for p in passages] + [r["question"] for r in train] + [p["title"] for p in passages]
    t = time.time()
    tok = train_tokenizer(texts, a.tok, vocab_size=a.vocab_size)
    dev = [p["text"] for p in squad_passages(load_squad(files[1])).values()]
    stats = {
        "vocab_size": len(tok),
        "train_seconds": time.time() - t,
        "training_texts": len(texts),
        "dev_compression": compression_stats(tok, dev),
        "url_example": tok.tokenize("https://www.example.com/index.html"),
    }
    write_json(f"{a.tok}/tokenizer_stats.json", stats)
    print(json.dumps(stats, indent=1), flush=True)


if __name__ == "__main__":
    main()
