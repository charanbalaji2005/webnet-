import numpy as np
import pytest
import torch

from webnet.evaluation.metrics import (
    average_precision,
    evaluate_run,
    expected_calibration_error,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    squad_v2_scores,
)
from webnet.evaluation.runner import paired_permutation_test
from webnet.indexing.lexical import MemoryLexicalIndex, TantivyIndex
from webnet.models.amra import AMRA, AMRAConfig
from webnet.models.rank import adaptive_depth, fit_temperature
from webnet.retrieval.bm25 import BM25Index
from webnet.retrieval.chunking import chunk_text
from webnet.retrieval.dense import DenseIndex
from webnet.retrieval.fusion import fixed_weight_hybrid, reciprocal_rank_fusion


def test_metrics_known_values():
    assert mrr_at_k(["a", "b", "c"], {"b"}) == 0.5
    assert recall_at_k(["a", "b"], {"b", "z"}, 2) == 0.5
    assert average_precision(["a", "b", "c"], {"a", "c"}) == pytest.approx((1 + 2 / 3) / 2)
    assert ndcg_at_k(["a", "b"], {"a": 1}) == 1.0
    assert ndcg_at_k(["b", "a"], {"a": 1}) == pytest.approx(1 / np.log2(3))
    m = evaluate_run({"q": ["x", "y"]}, {"q": {"y": 1}})
    assert m["mrr@10"] == 0.5 and m["recall@5"] == 1.0
    s = squad_v2_scores({"1": "the Eiffel Tower", "2": "", "3": "x"}, {"1": ["Eiffel tower"], "2": [], "3": ["y"]})
    assert s["exact_match"] == pytest.approx(200 / 3) and s["no_answer_accuracy"] == 100.0
    assert expected_calibration_error(np.array([1.0, 0.0]), np.array([1, 0])) == 0.0
    assert expected_calibration_error(np.array([0.9] * 10), np.array([0] * 10)) == pytest.approx(0.9)


def test_bm25_ranks_relevant_first():
    docs = ["gpu kernels and cuda memory", "baking bread with yeast", "cuda cuda optimization of kernels"]
    idx = BM25Index().fit(docs)
    assert idx.search("cuda kernels", 3)[0][0] in (0, 2)
    assert idx.search("bread", 1)[0][0] == 1
    assert idx.search("unknownterm") == []


def test_fusion():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    assert {fused[0][0], fused[1][0]} == {"a", "b"} and fused[-1][0] in ("c", "d")
    hyb = fixed_weight_hybrid({"a": 10, "b": 0}, {"b": 0.9, "c": 0.1}, alpha=0.5)
    assert hyb[0][0] in ("a", "b") and len(hyb) == 3


@pytest.mark.parametrize("kind", ["flat", "hnswlib", "faiss-hnsw"])
def test_dense_index(kind, tmp_path):
    rng = np.random.default_rng(0)
    v = rng.normal(size=(50, 16)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    idx = DenseIndex(16, kind=kind, max_elements=10)
    idx.add(v, np.arange(100, 150))
    s, i = idx.search(v[3:4], 5)
    assert i[0][0] == 103
    idx.delete([103])
    s, i = idx.search(v[3:4], 5)
    assert 103 not in i[0].tolist()
    idx.save(tmp_path)
    idx2 = DenseIndex.load(tmp_path)
    assert 103 not in idx2.search(v[3:4], 5)[1][0].tolist() and len(idx2) == 49
    if kind != "faiss-hnsw":
        assert np.allclose(idx2.get_vectors([104])[104], v[4], atol=1e-5)


def test_lexical_indexes(tmp_path):
    for cls in (TantivyIndex, MemoryLexicalIndex):
        idx = cls(tmp_path / cls.__name__)
        idx.add(1, "GPU", "cuda kernels optimize memory")
        idx.add(2, "Bread", "bread baking yeast")
        idx.commit()
        assert idx.search("cuda AND (memory", 5)[0][0] == 1  # query syntax is sanitised
        idx.delete([1])
        idx.commit()
        assert idx.search("cuda", 5) == []


def test_chunking_offsets():
    text = " ".join(f"Sentence number {i} has a few words." for i in range(60))
    chunks = chunk_text(text, max_words=40, overlap_words=10)
    assert len(chunks) > 3
    for c in chunks:
        assert text[c.char_start : c.char_end] == c.text
    assert chunks[1].char_start < chunks[0].char_end  # overlap


def test_amra_weights_and_missing_signals():
    m = AMRA(AMRAConfig(signals=["a", "b", "c"]))
    q = torch.zeros(1, 16)
    av = torch.tensor([[1.0, 0.0, 1.0]])
    w = m.weights(q, av)
    assert torch.allclose(w.sum(-1), torch.ones(1)) and w[0, 1] < 1e-6
    out = m(q, torch.rand(1, 4, 3), av)
    assert out["score"].shape == (1, 4) and (out["probability"] >= 0).all()


def test_amra_learns_query_dependent_weights():
    """Signal 0 is informative for queries with feature[0]=1, signal 1 otherwise."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    B, N = 256, 8
    qf = np.zeros((B, 16), np.float32)
    qf[: B // 2, 0] = 1
    S = rng.random((B, N, 2)).astype(np.float32)
    Y = np.zeros((B, N), np.float32)
    for b in range(B):
        j = 0 if b < B // 2 else 1
        Y[b, int(np.argmax(S[b, :, j]))] = 1
    m = AMRA(AMRAConfig(signals=["s0", "s1"]))
    opt = torch.optim.Adam(m.parameters(), lr=0.05)
    t = [torch.tensor(x) for x in (qf, S, np.ones((B, 2), np.float32), Y, np.ones((B, N), np.float32))]
    for _ in range(300):
        out = m(t[0], t[1], t[2])
        loss = m.loss(out, t[3], t[4])
        opt.zero_grad()
        loss.backward()
        opt.step()
    w = m.eval().weights(t[0], t[2]).detach()
    assert w[: B // 2, 0].mean() > 0.7 and w[B // 2 :, 1].mean() > 0.7


def test_amra_selection_and_early_exit(tmp_path):
    m = AMRA(AMRAConfig(signals=["a"], min_candidates=2, max_candidates=3, select_threshold=0.5))
    sel = m.select_candidates(np.array([0.9, 0.1, 0.8, 0.7, 0.6]))
    assert len(sel) == 3 and sel[0] == 0
    assert m.should_exit_early(np.array([1.0, 0.1, 0.0]), np.array([0.95, 0.1, 0.0]))
    assert not m.should_exit_early(np.array([1.0, 0.99, 0.0]), np.array([0.95, 0.9, 0.0]))
    m.save(tmp_path)
    assert AMRA.load(tmp_path).config.signals == ["a"]


def test_calibration_and_depth():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500).astype(float)
    noisy = np.where(rng.random(500) < 0.25, 1 - y, y)  # 25% label noise => +-5 logits are over-confident
    logits = (y * 2 - 1) * 5 + rng.normal(size=500)
    t, b = fit_temperature(logits, noisy)
    assert t > 1.0  # over-confident logits get softened
    assert fit_temperature(np.ones(4), np.ones(4)) == (1.0, 0.0)
    assert adaptive_depth(0.0, [10, 1, 1, 1, 1, 1], 2, 50) <= adaptive_depth(1.0, [1, 1, 1, 1, 1, 1], 2, 50)


def test_permutation_test():
    a = np.ones(50)
    assert paired_permutation_test(a, a.copy()) == 1.0
    assert paired_permutation_test(a, np.zeros(50)) < 0.01
