"""Dataset registry: sources, licences and how each dataset is used.

Licence notes summarise the publishers' terms as of the time of writing; always check
the original terms before redistributing data or models trained on it. WebNet never
redistributes dataset contents — scripts download them from the official source.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    tasks: tuple[str, ...]
    source: str  # HF hub id or URL
    license: str
    redistribution: str
    hf_config: str | None = None
    urls: dict[str, str] = field(default_factory=dict)
    test_splits: tuple[str, ...] = ()
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


REGISTRY: dict[str, DatasetSpec] = {
    s.name: s
    for s in [
        DatasetSpec(
            "squad_v2",
            ("extract", "embed", "rank", "query"),
            "rajpurkar/squad_v2",
            "CC BY-SA 4.0",
            "Allowed with attribution and share-alike.",
            urls={
                "train": "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/train-v2.0.json",
                "dev": "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v2.0.json",
            },
            test_splits=("dev",),
            notes="Official dev set is used as the held-out test set.",
        ),
        DatasetSpec(
            "ms_marco",
            ("embed", "rank"),
            "microsoft/ms_marco",
            "Microsoft MS MARCO terms (non-commercial research)",
            "Do not redistribute; models trained on it should note the non-commercial terms.",
            hf_config="v2.1",
            test_splits=("validation",),
        ),
        DatasetSpec(
            "trec_dl",
            ("rank",),
            "https://microsoft.github.io/msmarco/TREC-Deep-Learning",
            "Same as MS MARCO",
            "Evaluation only.",
            test_splits=("2019", "2020"),
            notes="Evaluation topics; never train on them.",
        ),
        DatasetSpec(
            "beir",
            ("embed", "rank"),
            "BeIR/<subset>",
            "Varies per subset (see BEIR paper Table)",
            "Check each subset; several are non-commercial.",
            test_splits=("test",),
            notes="Zero-shot evaluation only.",
        ),
        DatasetSpec(
            "natural_questions",
            ("extract", "embed"),
            "google-research-datasets/natural_questions",
            "CC BY-SA 3.0",
            "Allowed with attribution and share-alike.",
            test_splits=("validation",),
        ),
        DatasetSpec(
            "miracl",
            ("embed",),
            "miracl/miracl",
            "Apache 2.0",
            "Allowed.",
            test_splits=("dev",),
            notes="Multilingual retrieval (18 languages).",
        ),
        DatasetSpec(
            "wikipedia",
            ("pretrain", "tokenizer"),
            "wikimedia/wikipedia",
            "CC BY-SA 4.0 / GFDL",
            "Allowed with attribution and share-alike.",
            hf_config="20231101.en",
        ),
        DatasetSpec(
            "c4",
            ("pretrain", "trust"),
            "allenai/c4",
            "ODC-BY (Common Crawl terms apply)",
            "Allowed with attribution; Common Crawl ToU apply.",
            hf_config="en",
            notes="Common Crawl-derived subset.",
        ),
        DatasetSpec(
            "wikiqa",
            ("rank", "extract"),
            "microsoft/wiki_qa",
            "Microsoft Research Data License",
            "Research use; check terms.",
            test_splits=("test",),
        ),
        DatasetSpec(
            "hotpot_qa",
            ("extract", "query"),
            "hotpotqa/hotpot_qa",
            "CC BY-SA 4.0",
            "Allowed with attribution and share-alike.",
            hf_config="distractor",
            test_splits=("validation",),
            notes="Multi-hop; used for decomposition and multi-document evidence.",
        ),
        DatasetSpec(
            "webspam_uk2007",
            ("trust",),
            "https://chato.cl/webspam/datasets/uk2007/",
            "Research use (Yahoo! Research)",
            "Check terms; download manually.",
            notes="Host/page spam labels.",
        ),
    ]
}


def list_datasets() -> list[dict]:
    return [s.to_dict() for s in REGISTRY.values()]
