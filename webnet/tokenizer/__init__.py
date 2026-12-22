"""Byte-level BPE tokenizer for WebNet (trained from scratch)."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "[MASK]",
    "[QUERY]",
    "[DOC]",
    "[TITLE]",
    "[URL]",
    "[DATE]",
    "[EOS]",
    "[NOANSWER]",
]
# Frequent URL fragments kept whole so URLs compress well ("URL-aware tokenisation").
URL_TOKENS = ["https://", "http://", "www.", ".com", ".org", ".net", ".edu", ".gov", ".html", ".php", "/index"]
DEFAULT_VOCAB_SIZE = 16384


def build_untrained_tokenizer(lowercase: bool = False) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token=None, byte_fallback=False))
    norm = [normalizers.NFKC(), normalizers.Replace(Regex(r"\s+"), " ")]
    if lowercase:
        norm.append(normalizers.Lowercase())
    tok.normalizer = normalizers.Sequence(norm)
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            # isolate URL scheme / www so they never merge with neighbouring words
            pre_tokenizers.Split(Regex(r"https?://|www\."), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=True, use_regex=True),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    return tok


def train_tokenizer(
    texts: Iterable[str],
    output_dir: str | os.PathLike,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    min_frequency: int = 2,
    lowercase: bool = False,
    model_max_length: int = 512,
    show_progress: bool = False,
) -> PreTrainedTokenizerFast:
    """Train a byte-level BPE tokenizer and save it in Hugging Face format."""
    tok = build_untrained_tokenizer(lowercase)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        show_progress=show_progress,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    def batches(it: Iterable[str], n: int = 1000) -> Iterator[list[str]]:
        buf: list[str] = []
        for t in it:
            if t:
                buf.append(t)
            if len(buf) >= n:
                yield buf
                buf = []
        if buf:
            yield buf

    tok.train_from_iterator(batches(texts), trainer=trainer)
    tok.add_tokens([AddedToken(t, normalized=False, special=False) for t in URL_TOKENS])
    cls_id, sep_id = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", cls_id), ("[SEP]", sep_id)],
    )
    return save_hf_tokenizer(tok, output_dir, model_max_length)


def save_hf_tokenizer(tok: Tokenizer, output_dir: str | os.PathLike, model_max_length: int = 512) -> PreTrainedTokenizerFast:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    hf = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        model_max_length=model_max_length,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        additional_special_tokens=SPECIAL_TOKENS[5:],
    )
    save_tokenizer_files(hf, out)
    return hf


def save_tokenizer_files(tok: PreTrainedTokenizerFast, output_dir: str | os.PathLike) -> None:
    """``save_pretrained`` plus an explicit ``special_tokens_map.json`` (newer transformers
    versions fold it into tokenizer_config.json; the Hub layout expects the file)."""
    out = Path(output_dir)
    tok.save_pretrained(str(out))
    smap = out / "special_tokens_map.json"
    if not smap.exists():
        smap.write_text(
            json.dumps(
                {
                    "pad_token": "[PAD]",
                    "unk_token": "[UNK]",
                    "cls_token": "[CLS]",
                    "sep_token": "[SEP]",
                    "mask_token": "[MASK]",
                    "additional_special_tokens": SPECIAL_TOKENS[5:],
                },
                indent=2,
            )
        )


def load_tokenizer(path: str | os.PathLike) -> PreTrainedTokenizerFast:
    tok = PreTrainedTokenizerFast.from_pretrained(str(path))
    if tok.pad_token is None:
        tok.pad_token = "[PAD]"
    return tok


def compression_stats(tok: PreTrainedTokenizerFast, texts: list[str]) -> dict[str, float]:
    """Bytes per token and words per token — the usual compression measures."""
    enc = tok(texts, add_special_tokens=False)["input_ids"]
    n_tok = sum(len(e) for e in enc)
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    n_words = sum(len(t.split()) for t in texts)
    return {
        "bytes_per_token": n_bytes / max(n_tok, 1),
        "tokens_per_word": n_tok / max(n_words, 1),
        "num_texts": len(texts),
        "num_tokens": n_tok,
    }
