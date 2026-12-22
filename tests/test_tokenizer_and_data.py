import numpy as np
import torch
from transformers import AutoTokenizer

from tests.conftest import TOPICS, tiny_config
from webnet.datasets.builders import build_query_examples, build_trust_examples, corrupt_page
from webnet.datasets.processing import (
    MinHashDeduplicator,
    contamination_report,
    deduplicate,
    group_split,
    quality_ok,
    validate_relevance_labels,
)
from webnet.textutils import detect_language, split_sentences
from webnet.tokenizer import SPECIAL_TOKENS, compression_stats
from webnet.training.collators import EmbedCollator, ExtractCollator, QueryCollator, RankCollator, TrustCollator


def test_tokenizer_special_tokens_and_urls(tok, tok_dir):
    assert tok.pad_token_id == 0 and tok.cls_token_id == 2 and tok.sep_token_id == 3 and tok.mask_token_id == 4
    for t in SPECIAL_TOKENS[2:]:
        assert tok.convert_tokens_to_ids(t) != tok.unk_token_id
    pieces = tok.tokenize("see https://www.example.com/index.html")
    assert "https://" in pieces and "www." in pieces and ".com" in pieces
    text = "Bread baking — naïve café 東京 😀"
    assert tok.decode(tok(text, add_special_tokens=False)["input_ids"]).strip() == text  # byte-level: lossless
    hf = AutoTokenizer.from_pretrained(str(tok_dir))
    assert hf("hello world")["input_ids"] == tok("hello world")["input_ids"]
    pair = tok("q", "d")["input_ids"]
    assert pair[0] == 2 and pair.count(3) == 2
    assert compression_stats(tok, list(TOPICS.values()))["bytes_per_token"] > 1.5
    assert (tok_dir / "special_tokens_map.json").exists() and (tok_dir / "tokenizer.json").exists()


def test_language_and_sentences():
    assert detect_language("¿Cómo se hace el pan en casa para la familia?")[0] == "es"
    assert detect_language("東京の天気はどうですか")[0] in ("ja", "zh")
    assert detect_language("How does the GPU work?")[0] == "en"
    text = "First one. Second one! Third?"
    sents = split_sentences(text)
    assert [text[s:e] for s, e, _ in sents] == ["First one.", "Second one!", "Third?"]


def test_dedup_quality_contamination_splits():
    a = "the quick brown fox jumps over the lazy dog " * 5
    keep = deduplicate([a, a, a + "today", "something else entirely different words here now"])
    assert keep == [0, 3]
    mh = MinHashDeduplicator()
    assert mh.add(a) is None and mh.add(a + " end") == 0
    assert not quality_ok("too short")[0]
    assert quality_ok(" ".join(["word"] * 30))[0]
    rep = contamination_report([TOPICS["gpu"]], [TOPICS["gpu"], TOPICS["bread"]], n=8)
    assert rep["contaminated_items"] == 1
    sp = group_split([f"t{i}" for i in range(100)], (0.8, 0.1, 0.1))
    assert not (sp["train"] & sp["validation"]) and not (sp["train"] & sp["test"]) and len(sp["train"]) == 80
    assert not validate_relevance_labels([{"query": "q", "positive": "p", "negatives": ["p"]}])["ok"]


QA = [
    {"id": str(i), "question": q, "context": c, "answers": a, "title": t, "is_impossible": not a, "paragraph_id": f"{t}#0"}
    for i, (q, c, a, t) in enumerate(
        [
            (
                "Who created Python?",
                TOPICS["python"],
                [{"text": "Guido van Rossum", "answer_start": TOPICS["python"].index("Guido")}],
                "Python",
            ),
            (
                "When was the Roman Empire founded?",
                TOPICS["rome"],
                [{"text": "27 BC", "answer_start": TOPICS["rome"].index("27 BC")}],
                "Rome",
            ),
            ("What is the capital of Mars?", TOPICS["ocean"], [], "Ocean"),
            (
                "How many threads do GPU kernels run?",
                TOPICS["gpu"],
                [{"text": "thousands", "answer_start": TOPICS["gpu"].index("thousands")}],
                "GPU",
            ),
        ]
    )
]


def test_query_and_trust_builders():
    ex = build_query_examples(QA * 3, seed=0, typo_rate=0.0, compound_rate=0.5)
    assert any(e.get("compound") for e in ex) and any(e["ambiguity"] == 1 for e in ex)
    q = next(e for e in ex if e["query"] == "Who created Python?")
    assert q["intent"] == "person" and q["expansion"]
    comp = next(e for e in ex if e.get("compound"))
    assert comp["split_chars"][0] < len(comp["query"])
    import random

    text, url = corrupt_page(TOPICS["bread"], "Bread", random.Random(1))
    assert url.startswith("http")
    rows = build_trust_examples([{"text": t, "title": k} for k, t in TOPICS.items()] * 4, seed=0)
    assert len(rows[0]["signals"]) == 10 and len(rows[0]["features"]) == 12


def test_collators(tok):
    cfg = tiny_config("query", len(tok))
    b = QueryCollator(tok, cfg)(build_query_examples(QA, seed=0, compound_rate=1.0))
    assert b["labels"]["expansion"].shape[1] == len(tok)
    assert (b["labels"]["ner"] != -100).any()
    rec = {
        "query": "who created python",
        "positive": TOPICS["python"],
        "negatives": [TOPICS["bread"], TOPICS["gpu"]],
        "positive_bm25": 3.0,
        "negative_bm25": [1.0, 0.5],
        "answers": ["guido van rossum"],
    }
    e = EmbedCollator(tok, num_negatives=1)([rec, rec])
    assert e["doc_input_ids"].shape[0] == 4
    r = RankCollator(tok, group_size=3)([rec, rec])
    assert r["input_ids"].shape[0] == 6 and r["labels"].tolist() == [1, 0, 0, 1, 0, 0]
    assert r["aux_labels"]["evidence"][0] == 1.0
    t = TrustCollator(tok)(build_trust_examples([{"text": TOPICS["gpu"], "title": "GPU"}] * 2))
    assert t["features"].shape == (2, 12)
    x = ExtractCollator(tok, max_len=64, stride=16)(QA)
    for i, r in enumerate(QA):
        st, en = int(x["start_positions"][i]), int(x["end_positions"][i])
        if r["is_impossible"]:
            assert st == en == 0
        else:  # the labelled tokens decode to the gold answer
            span = tok.decode(x["input_ids"][i, st : en + 1]).strip().lower()
            assert r["answers"][0]["text"].lower() in span or span in r["answers"][0]["text"].lower()
    assert torch.equal(x["answerable"], torch.tensor([1, 1, 0, 1]))
    assert np.isin(x["sentence_labels"].unique().numpy(), [-100, 0, 1]).all()
