import pytest
import torch

from tests.conftest import tiny_config
from webnet.models import TASK_TO_CLASS, WebNetConfig, count_parameters, load_task_model, make_config, model_for_config
from webnet.models.presets import TARGET_PARAMS

V = 500


def ids_mask(b=2, n=24):
    torch.manual_seed(0)
    ids = torch.randint(12, V, (b, n))
    mask = torch.ones_like(ids)
    if b > 1:
        mask[1, n // 2 :] = 0
    return ids, mask


@pytest.mark.parametrize("task", ["query", "embed", "rank", "trust", "extract"])
def test_target_parameter_counts_near_spec(task):
    m = model_for_config(make_config(task, "target", vocab_size=16395))
    n = count_parameters(m)
    assert abs(n - TARGET_PARAMS[task]) / TARGET_PARAMS[task] < 0.15, n


def test_config_validation():
    with pytest.raises(ValueError):
        WebNetConfig(task="nope")
    with pytest.raises(ValueError):
        WebNetConfig(hidden_size=100, num_attention_heads=8)
    with pytest.raises(ValueError):
        WebNetConfig(num_attention_heads=8, num_key_value_heads=3)
    with pytest.raises(ValueError):
        WebNetConfig(task="embed", embedding_dim=64, matryoshka_dims=[16, 32])
    with pytest.raises(ValueError):
        WebNetConfig(num_hidden_layers=2, early_exit_layers=[5])


def _loss(task, m, ids, mask):
    if task == "query":
        return m(
            ids,
            mask,
            labels={
                "intent": torch.tensor([0, 1]),
                "keyword": torch.zeros_like(ids),
                "ambiguity": torch.tensor([0, -100]),
                "expansion": torch.zeros(2, V),
            },
        ).loss
    if task == "embed":
        return m(ids, mask, ids.flip(0), mask.flip(0)).loss
    if task == "rank":
        return m(
            ids.repeat(2, 1),
            mask.repeat(2, 1),
            labels=torch.tensor([1.0, 0, 1, 0]),
            group_size=2,
            loss_type="hybrid",
            aux_labels={"lexical": torch.rand(4)},
        ).loss
    if task == "trust":
        return m(ids, mask, signal_labels=torch.ones(2, 10), quality_labels=torch.tensor([1.0, 0])).loss
    return m(
        ids,
        mask,
        start_positions=torch.tensor([3, 0]),
        end_positions=torch.tensor([5, 0]),
        answerable=torch.tensor([1, 0]),
        sentence_labels=torch.zeros_like(ids),
    ).loss


@pytest.mark.parametrize("task", ["query", "embed", "rank", "trust", "extract"])
def test_forward_backward_and_grads(task):
    m = model_for_config(tiny_config(task, V))
    ids, mask = ids_mask()
    loss = _loss(task, m, ids, mask)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.requires_grad and p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_gradient_checkpointing_matches():
    torch.manual_seed(0)
    m = model_for_config(tiny_config("extract", V))
    ids, mask = ids_mask()
    m.train()
    a = _loss("extract", m, ids, mask)
    m.enable_gradient_checkpointing(True)
    b = _loss("extract", m, ids, mask)
    assert torch.allclose(a, b, atol=1e-5)
    b.backward()


def test_padding_invariance():
    """Extra padding must not change the pooled embedding."""
    m = model_for_config(tiny_config("embed", V)).eval()
    ids, _ = ids_mask(1, 10)
    e1 = m.encode(ids, torch.ones_like(ids))
    ids2 = torch.cat([ids, torch.zeros(1, 6, dtype=torch.long)], 1)
    mask2 = torch.cat([torch.ones(1, 10, dtype=torch.long), torch.zeros(1, 6, dtype=torch.long)], 1)
    assert torch.allclose(e1, m.encode(ids2, mask2), atol=1e-5)


def test_matryoshka_and_normalization():
    m = model_for_config(tiny_config("embed", V)).eval()
    ids, mask = ids_mask()
    for d in (16, 32, 64):
        e = m.encode(ids, mask, dim=d)
        assert e.shape == (2, d)
        assert torch.allclose(e.norm(dim=-1), torch.ones(2), atol=1e-5)
    with pytest.raises(ValueError):
        m.encode(ids, mask, dim=20)


def test_dynamic_length_beyond_rope_cache():
    m = model_for_config(tiny_config("trust", V, max_position_embeddings=16)).eval()
    ids = torch.randint(12, V, (1, 40))
    out = m(ids, torch.ones_like(ids))
    assert out.quality_logits.shape == (1,)


def test_early_exit_and_router():
    m = model_for_config(tiny_config("rank", V, early_exit_threshold=0.0)).eval()
    ids, mask = ids_mask()
    out = m(ids, mask, early_exit=True)
    assert out.exited_at_layer == 0  # threshold 0 => always exit at the first exit point
    full = m(ids, mask, early_exit=False)
    assert full.exited_at_layer == 1
    r = model_for_config(tiny_config("query", V, use_router=True, router_threshold=1.1)).eval()
    o = r(ids, mask)  # threshold > 1 => every layer skipped at inference
    assert torch.isfinite(o.intent_logits).all()


def test_separate_encoders():
    m = model_for_config(tiny_config("embed", V, shared_encoder=False))
    assert m.doc_encoder is not None
    ids, mask = ids_mask()
    assert torch.isfinite(m(ids, mask, ids, mask).loss)


@pytest.mark.parametrize("task", list(TASK_TO_CLASS))
def test_save_load_roundtrip(task, tmp_path):
    m = model_for_config(tiny_config(task, V)).eval()
    m.save_pretrained(str(tmp_path))
    m2 = load_task_model(str(tmp_path)).eval()
    assert type(m2) is type(m)
    for k, v in m.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k]), k
    assert (tmp_path / "model.safetensors").exists()
    # outputs (not just weights) must match: catches uninitialised non-persistent state
    ids = torch.randint(12, V, (2, 12))
    o1, o2 = m(ids, torch.ones_like(ids)), m2(ids, torch.ones_like(ids))
    t1 = next(v for v in o1.values() if isinstance(v, torch.Tensor))
    t2 = next(v for v in o2.values() if isinstance(v, torch.Tensor))
    assert torch.isfinite(t2).all() and torch.allclose(t1, t2, atol=1e-6)
