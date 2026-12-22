from __future__ import annotations

import os
import random

import pytest
import torch

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
torch.set_num_threads(1)

TOPICS = {
    "gpu": "GPU kernels run thousands of threads. CUDA optimization improves memory coalescing and occupancy. "
    "Shared memory reduces global memory traffic for matrix multiplication kernels.",
    "bread": "Bread baking needs flour, water, yeast and salt. The dough rises during fermentation before baking "
    "in a hot oven for about forty minutes.",
    "rome": "The Roman Empire was founded in 27 BC when Augustus became emperor. Rome controlled the Mediterranean "
    "for centuries before the western empire fell in 476.",
    "python": "Python is a programming language created by Guido van Rossum in 1991. It is widely used for data "
    "science, web development and automation.",
    "ocean": "The Pacific Ocean is the largest ocean on Earth. It covers about 165 million square kilometres and "
    "contains the Mariana Trench.",
}


def corpus(n: int = 400) -> list[str]:
    rng = random.Random(0)
    texts = list(TOPICS.values())
    words = " ".join(texts).split()
    for _ in range(n):
        texts.append(" ".join(rng.choice(words) for _ in range(20)))
    texts += ["https://www.example.com/index.html", "What is CUDA optimization?", "Who founded Python?"]
    return texts


@pytest.fixture(scope="session")
def tok_dir(tmp_path_factory):
    from webnet.tokenizer import train_tokenizer

    d = tmp_path_factory.mktemp("tok")
    train_tokenizer(corpus(), d, vocab_size=800, min_frequency=1)
    return d


@pytest.fixture(scope="session")
def tok(tok_dir):
    from webnet.tokenizer import load_tokenizer

    return load_tokenizer(tok_dir)


TINY = dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)


def tiny_config(task: str, vocab: int, **kw):
    from webnet.models import WebNetConfig

    extra = dict(TINY)
    if task == "embed":
        extra.update(embedding_dim=64, matryoshka_dims=[16, 32, 64])
    if task in ("query", "rank"):
        extra.update(early_exit_layers=[0])
    extra.update(kw)
    return WebNetConfig(task=task, vocab_size=vocab, **extra)


@pytest.fixture(scope="session")
def model_dirs(tmp_path_factory, tok, tok_dir):
    """Randomly initialised tiny models saved like real checkpoints (for pipeline tests only)."""
    from webnet.models import model_for_config

    root = tmp_path_factory.mktemp("base")
    torch.manual_seed(0)
    for task in ("query", "embed", "rank", "trust", "extract"):
        m = model_for_config(tiny_config(task, len(tok)))
        m.save_pretrained(str(root / task))
        tok.save_pretrained(str(root / task))
    return root
