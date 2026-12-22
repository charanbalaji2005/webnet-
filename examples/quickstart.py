"""Index a folder and search it with WebNet.

python examples/quickstart.py ./documents "How does GPU kernel optimization work?"
"""

import sys

from webnet import WebNet

folder = sys.argv[1] if len(sys.argv) > 1 else "./documents"
query = sys.argv[2] if len(sys.argv) > 2 else "How does GPU kernel optimization work?"

engine = WebNet.from_pretrained("checkpoints/base", index_dir="webnet_index")  # or "USERNAME/WebNet-Base"
print(engine.index(folder))
for r in engine.search(query, top_k=5):
    print(f"{r.relevance_score:.3f}  {r.title}  {r.url}")
    if r.evidence and r.evidence["answer"]:
        c = r.evidence["citation"]
        print(f"   answer: {r.evidence['answer']!r}  [{c['url']} chars {c['char_start']}-{c['char_end']}]")
    if r.source_quality is not None:
        print(f"   source quality (heuristic): {r.source_quality:.2f} ± {r.source_quality_uncertainty:.2f}")
