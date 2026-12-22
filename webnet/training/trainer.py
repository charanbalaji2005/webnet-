"""Generic PyTorch trainer used by every WebNet model.

Features: AdamW with decoupled weight decay (no decay on norms/biases/embeddings),
linear warmup + cosine decay, BF16/FP16 autocast (GradScaler for FP16), gradient
accumulation, gradient clipping, gradient checkpointing, NaN/Inf detection with step
skipping, automatic OOM back-off (micro-batch splitting), periodic checkpoints with
rotation, exact resume (model/optimizer/scheduler/scaler/RNG), early stopping on an
evaluation metric, TensorBoard logging, memory monitoring, optional DDP and an
optional wall-clock budget.
"""

from __future__ import annotations

import math
import os
import random
import shutil
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from ..utils import logger, memory_stats, read_json, seed_everything, select_device, write_json


@dataclass
class TrainConfig:
    output_dir: str = "checkpoints/run"
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.98)
    warmup_ratio: float = 0.06
    max_steps: int = 1000
    batch_size: int = 32
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    precision: str = "auto"  # auto | fp32 | bf16 | fp16
    gradient_checkpointing: bool = False
    log_steps: int = 10
    eval_steps: int = 200
    save_steps: int = 200
    save_total_limit: int = 2
    early_stopping_patience: int = 0  # 0 disables
    metric_for_best: str = "loss"
    greater_is_better: bool = False
    seed: int = 42
    deterministic: bool = False
    max_nan_skips: int = 20
    time_budget_s: float | None = None
    device: str | None = None
    rich_progress: bool = True
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> TrainConfig:
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "betas" in known:
            known["betas"] = tuple(known["betas"])
        return cls(**known)


def build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name or "embed_tokens" in name or name.endswith("bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    kw: dict[str, Any] = {"lr": cfg.learning_rate, "betas": cfg.betas, "eps": 1e-8}
    if torch.cuda.is_available():
        kw["fused"] = True
    try:
        return torch.optim.AdamW(groups, **kw)
    except (RuntimeError, TypeError):
        kw.pop("fused", None)
        return torch.optim.AdamW(groups, **kw)


def warmup_cosine(optimizer: torch.optim.Optimizer, warmup: int, total: int, min_ratio: float = 0.1):
    def fn(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        prog = min(1.0, (step - warmup) / max(total - warmup, 1))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


def _resolve_precision(precision: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return torch.bfloat16 if precision == "bf16" and device.type == "cpu" else None
    if precision == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]


def _to_device(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        elif isinstance(v, dict):
            out[k] = _to_device(v, device)
        else:
            out[k] = v
    return out


def split_batch(batch: dict) -> list[dict]:
    """Split a batch in two along dim 0 (respecting ``group_size`` for listwise batches)."""

    def first_tensor(d):
        for v in d.values():
            if isinstance(v, torch.Tensor):
                return v
            if isinstance(v, dict):
                t = first_tensor(v)
                if t is not None:
                    return t
        return None

    n = first_tensor(batch).shape[0]
    g = batch.get("group_size") or 1
    half = (n // g // 2) * g
    if half == 0:
        raise RuntimeError("cannot split batch further")

    def cut(d, sl):
        res = {}
        for k, v in d.items():
            if isinstance(v, torch.Tensor) and v.dim() > 0 and v.shape[0] == n:
                res[k] = v[sl]
            elif isinstance(v, dict):
                res[k] = cut(v, sl)
            else:
                res[k] = v
        return res

    return [cut(batch, slice(0, half)), cut(batch, slice(half, n))]


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_batches: Iterable[dict],
        cfg: TrainConfig,
        eval_fn: Callable[[nn.Module], dict[str, float]] | None = None,
        forward_fn: Callable[[nn.Module, dict], torch.Tensor] | None = None,
        save_fn: Callable[[nn.Module, Path], None] | None = None,
        on_step: Callable[[int, float], None] | None = None,
    ) -> None:
        self.cfg = cfg
        seed_everything(cfg.seed, cfg.deterministic)
        self.distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
        if self.distributed and not dist.is_initialized():
            dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0))) if torch.cuda.is_available() else None
        self.rank = dist.get_rank() if self.distributed else 0
        self.device = (
            torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
            if self.distributed and torch.cuda.is_available()
            else select_device(cfg.device)
        )
        self.model = model.to(self.device)
        if cfg.gradient_checkpointing and hasattr(model, "enable_gradient_checkpointing"):
            model.enable_gradient_checkpointing(True)
        self.raw_model = model
        if self.distributed:
            self.model = nn.parallel.DistributedDataParallel(
                model, device_ids=[self.device.index] if self.device.type == "cuda" else None, find_unused_parameters=True
            )
        self.train_batches = train_batches
        self.eval_fn = eval_fn
        self.forward_fn = forward_fn or (lambda m, b: m(**b).loss)
        self.save_fn = save_fn or (lambda m, p: m.save_pretrained(str(p)))
        self.on_step = on_step
        self.optimizer = build_optimizer(self.raw_model, cfg)
        self.scheduler = warmup_cosine(self.optimizer, int(cfg.warmup_ratio * cfg.max_steps), cfg.max_steps)
        self.amp_dtype = _resolve_precision(cfg.precision, self.device)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_dtype == torch.float16)
        self.out = Path(cfg.output_dir)
        self.step = 0
        self.best_metric: float | None = None
        self.bad_evals = 0
        self.nan_skips = 0
        self.history: list[dict] = []
        self.writer = None
        if self.rank == 0:
            self.out.mkdir(parents=True, exist_ok=True)
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(str(self.out / "tensorboard"))
            except Exception as e:  # tensorboard optional
                logger.warning("TensorBoard disabled: %s", e)

    # ------------------------------------------------------------- checkpointing
    def save_checkpoint(self) -> Path:
        ck = self.out / f"checkpoint-{self.step}"
        ck.mkdir(parents=True, exist_ok=True)
        self.save_fn(self.raw_model, ck)
        torch.save(
            {
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "scaler": self.scaler.state_dict(),
                "step": self.step,
                "best_metric": self.best_metric,
                "bad_evals": self.bad_evals,
                "rng": {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                },
            },
            ck / "trainer_state.pt",
        )
        write_json(ck / "train_config.json", asdict(self.cfg))
        ckpts = sorted(self.out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        for old in ckpts[: max(0, len(ckpts) - self.cfg.save_total_limit)]:
            shutil.rmtree(old, ignore_errors=True)
        return ck

    def latest_checkpoint(self) -> Path | None:
        ckpts = sorted(self.out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        return ckpts[-1] if ckpts else None

    def resume(self, load_weights: Callable[[nn.Module, Path], None]) -> bool:
        ck = self.latest_checkpoint()
        if ck is None:
            return False
        load_weights(self.raw_model, ck)
        st = torch.load(ck / "trainer_state.pt", map_location="cpu", weights_only=False)
        self.optimizer.load_state_dict(st["optimizer"])
        self.scheduler.load_state_dict(st["scheduler"])
        self.scaler.load_state_dict(st["scaler"])
        self.step, self.best_metric, self.bad_evals = st["step"], st["best_metric"], st["bad_evals"]
        random.setstate(st["rng"]["python"])
        np.random.set_state(st["rng"]["numpy"])
        torch.set_rng_state(st["rng"]["torch"])
        if st["rng"]["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["rng"]["cuda"])
        logger.info("resumed from %s at step %d", ck, self.step)
        return True

    # ------------------------------------------------------------------ training
    def _backward(self, batch: dict, scale: float) -> float:
        with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
            loss = self.forward_fn(self.model, batch)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        self.scaler.scale(loss * scale).backward()
        return float(loss.detach())

    def _micro_step(self, batch: dict, scale: float) -> float:
        try:
            return self._backward(batch, scale)
        except torch.OutOfMemoryError:
            # dynamic batch sizing: free memory and retry on two halves
            self.optimizer.zero_grad(set_to_none=False)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            logger.warning("OOM at step %d; splitting micro-batch", self.step)
            parts = split_batch(batch)
            return sum(self._micro_step(p, scale / len(parts)) for p in parts) / len(parts)

    def _evaluate(self) -> dict[str, float] | None:
        if self.eval_fn is None or self.rank != 0:
            return None
        self.raw_model.eval()
        with torch.no_grad():
            metrics = self.eval_fn(self.raw_model)
        self.raw_model.train()
        for k, v in metrics.items():
            if self.writer and isinstance(v, (int, float)):
                self.writer.add_scalar(f"eval/{k}", v, self.step)
        return metrics

    def fit(self) -> dict:
        cfg = self.cfg
        self.raw_model.train()
        it = iter(self.train_batches)
        t0 = time.time()
        last_log = t0
        samples = 0
        running: list[float] = []
        stop_reason = "max_steps"
        progress = None
        task = None
        if cfg.rich_progress and self.rank == 0:
            from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

            progress = Progress(
                TextColumn("[bold]train"),
                BarColumn(),
                TextColumn("{task.completed}/{task.total}"),
                TextColumn("{task.fields[info]}"),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
            )
            progress.start()
            task = progress.add_task("train", total=cfg.max_steps, completed=self.step, info="")
        try:
            while self.step < cfg.max_steps:
                self.optimizer.zero_grad(set_to_none=True)
                step_loss, ok = 0.0, True
                for _ in range(cfg.grad_accum_steps):
                    try:
                        batch = next(it)
                    except StopIteration:
                        it = iter(self.train_batches)
                        batch = next(it)
                    batch = _to_device(batch, self.device)
                    try:
                        step_loss += self._micro_step(batch, 1.0 / cfg.grad_accum_steps) / cfg.grad_accum_steps
                    except FloatingPointError:
                        ok = False
                        break
                    samples += next(v.shape[0] for v in batch.values() if isinstance(v, torch.Tensor))
                if ok:
                    self.scaler.unscale_(self.optimizer)
                    gnorm = torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), cfg.max_grad_norm)
                    ok = bool(torch.isfinite(gnorm))
                if not ok:  # NaN detection: skip update, keep going unless it keeps happening
                    self.nan_skips += 1
                    self.optimizer.zero_grad(set_to_none=True)
                    self.scaler.update()
                    logger.warning("non-finite loss/grad at step %d (skip %d)", self.step, self.nan_skips)
                    if self.nan_skips > cfg.max_nan_skips:
                        stop_reason = "too_many_nans"
                        break
                    continue
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.step += 1
                running.append(step_loss)
                if self.on_step:
                    self.on_step(self.step, step_loss)
                if self.step % cfg.log_steps == 0 or self.step == cfg.max_steps:
                    now = time.time()
                    rec = {
                        "step": self.step,
                        "loss": float(np.mean(running)),
                        "lr": self.scheduler.get_last_lr()[0],
                        "grad_norm": float(gnorm),
                        "samples_per_s": samples / max(now - last_log, 1e-9),
                        "elapsed_s": now - t0,
                        **memory_stats(self.device),
                    }
                    running, samples, last_log = [], 0, now
                    self.history.append(rec)
                    if self.writer:
                        for k, v in rec.items():
                            if k != "step":
                                self.writer.add_scalar(f"train/{k}", v, self.step)
                    if progress:
                        mem = rec.get("peak_vram_mib", rec.get("ram_mib", 0))
                        progress.update(
                            task,
                            completed=self.step,
                            info=f"loss {rec['loss']:.4f} lr {rec['lr']:.2e} {rec['samples_per_s']:.1f}/s mem {mem:.0f}MiB",
                        )
                if self.eval_fn and cfg.eval_steps and self.step % cfg.eval_steps == 0:
                    metrics = self._evaluate()
                    if metrics is not None:
                        self.history.append({"step": self.step, "eval": metrics})
                        val = metrics.get(cfg.metric_for_best)
                        if val is not None:
                            better = self.best_metric is None or (
                                val > self.best_metric if cfg.greater_is_better else val < self.best_metric
                            )
                            if better:
                                self.best_metric, self.bad_evals = val, 0
                                self.save_fn(self.raw_model, self.out / "best")
                            else:
                                self.bad_evals += 1
                                if cfg.early_stopping_patience and self.bad_evals >= cfg.early_stopping_patience:
                                    stop_reason = "early_stopping"
                                    break
                if self.rank == 0 and cfg.save_steps and self.step % cfg.save_steps == 0:
                    self.save_checkpoint()
                if cfg.time_budget_s and time.time() - t0 > cfg.time_budget_s:
                    stop_reason = "time_budget"
                    break
        finally:
            if progress:
                progress.stop()
        final_metrics = None
        if self.rank == 0:
            self.save_checkpoint()
            final_metrics = self._evaluate()
            if final_metrics is not None:
                self.history.append({"step": self.step, "eval": final_metrics})
                val = final_metrics.get(cfg.metric_for_best)
                if val is not None and (
                    self.best_metric is None or (val > self.best_metric if cfg.greater_is_better else val < self.best_metric)
                ):
                    self.best_metric = val
                    self.save_fn(self.raw_model, self.out / "best")
            if not (self.out / "best").exists():
                self.save_fn(self.raw_model, self.out / "best")
            write_json(self.out / "train_history.json", self.history)
            if self.writer:
                self.writer.close()
        return {
            "steps": self.step,
            "stop_reason": stop_reason,
            "best_metric": self.best_metric,
            "final_eval": final_metrics,
            "nan_skips": self.nan_skips,
            "wall_time_s": time.time() - t0,
        }


def load_trainer_history(path: str | Path) -> list[dict]:
    return read_json(Path(path) / "train_history.json")
