"""Build a citation-carrying context block for an LLM / agent from WebNet results.

Only verbatim passages and spans are passed on, each with its source URL, so the
downstream model can cite instead of inventing sources.
"""

from webnet import WebNet


def build_context(engine: WebNet, question: str, k: int = 4) -> str:
    blocks = []
    for i, r in enumerate(engine.search(question, top_k=k), 1):
        ev = (r.evidence or {}).get("answer")
        blocks.append(f"[{i}] {r.title} — {r.url}\n{r.passage.strip()}" + (f'\nKey span: "{ev}"' if ev else ""))
    return "Answer using only the sources below and cite them as [n].\n\n" + "\n\n".join(blocks)


if __name__ == "__main__":
    eng = WebNet.from_pretrained("checkpoints/base", index_dir="webnet_index")
    print(build_context(eng, "When was the Roman Empire founded?"))
