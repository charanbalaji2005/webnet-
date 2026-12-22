import math

import torch

from tests.conftest import tiny_config
from webnet.models import model_for_config
from webnet.training.trainer import TrainConfig, Trainer, split_batch


def _batches(seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(12, 200, (8, 16), generator=g)
    while True:
        yield {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "start_positions": torch.full((8,), 3),
            "end_positions": torch.full((8,), 4),
            "answerable": torch.ones(8, dtype=torch.long),
        }


def test_trainer_overfits_and_resumes(tmp_path):
    torch.manual_seed(0)
    m = model_for_config(tiny_config("extract", 200))
    cfg = TrainConfig(
        output_dir=str(tmp_path),
        max_steps=40,
        learning_rate=3e-3,
        log_steps=5,
        save_steps=20,
        eval_steps=0,
        rich_progress=False,
        warmup_ratio=0.1,
    )
    tr = Trainer(m, _batches(), cfg, eval_fn=lambda mm: {"loss": 0.0})
    res = tr.fit()
    losses = [h["loss"] for h in tr.history if "loss" in h]
    assert res["steps"] == 40 and losses[-1] < losses[0] * 0.5
    assert (tmp_path / "best" / "model.safetensors").exists()
    assert (tmp_path / "train_history.json").exists() and list(tmp_path.glob("tensorboard/*"))
    # resume continues from the saved step with identical optimizer state
    m2 = model_for_config(tiny_config("extract", 200))
    cfg2 = TrainConfig(**{**cfg.__dict__, "max_steps": 45})
    tr2 = Trainer(m2, _batches(), cfg2)
    from webnet.training.tasks import _load_weights

    assert tr2.resume(_load_weights) and tr2.step == 40
    for k, v in tr.raw_model.state_dict().items():
        assert torch.allclose(v, tr2.raw_model.state_dict()[k])
    assert tr2.fit()["steps"] == 45


def test_nan_detection_skips_steps(tmp_path):
    m = model_for_config(tiny_config("extract", 200))
    calls = {"n": 0}

    def fwd(model, batch):
        calls["n"] += 1
        loss = model(**batch).loss
        return loss * float("nan") if calls["n"] % 2 == 0 else loss

    cfg = TrainConfig(
        output_dir=str(tmp_path), max_steps=5, log_steps=1, save_steps=0, eval_steps=0, rich_progress=False, max_nan_skips=50
    )
    res = Trainer(m, _batches(), cfg, forward_fn=fwd).fit()
    assert res["steps"] == 5 and res["nan_skips"] >= 4
    assert all(math.isfinite(p.sum().item()) for p in m.parameters())


def test_split_batch_respects_groups():
    b = {"input_ids": torch.zeros(12, 4), "labels": torch.zeros(12), "group_size": 4, "aux": {"x": torch.zeros(12)}}
    a, c = split_batch(b)
    assert a["input_ids"].shape[0] == 4 and c["input_ids"].shape[0] == 8 and c["aux"]["x"].shape[0] == 8
