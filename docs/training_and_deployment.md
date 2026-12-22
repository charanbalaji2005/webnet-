# Training, deployment and security

## Training

```bash
webnet dataset prepare && webnet tokenizer train
webnet train all --profile gpu6 --preset target         # sequential: query, embed, rank, trust, extract
webnet train embed --resume                              # resumes model/optimizer/scheduler/scaler/RNG exactly
tensorboard --logdir checkpoints/run
```

Trainer features (`webnet/training/trainer.py`): AdamW (no decay on norms/biases/embeddings; fused on CUDA), linear warmup + cosine decay, BF16/FP16 autocast with GradScaler for FP16, gradient accumulation, clipping, gradient checkpointing, NaN/Inf detection with step skipping and abort threshold, OOM back-off (micro-batch splitting that respects listwise groups), checkpoint rotation, early stopping on a validation metric, best-model export, TensorBoard, RAM/VRAM monitoring, optional DDP (`torchrun`), wall-clock budget, deterministic mode (`deterministic: true`).

Optional MLM pretraining: `webnet.training.tasks.pretrain_mlm(...)`, then pass `init_from=` to `train_embed/train_rank/train_extract`.

### RTX 4050 (6 GB) / i5-13420H / 16 GB RAM

Use `configs/train_gpu_6gb.yaml`: BF16, gradient checkpointing, batch sizes that fit 6 GB with accumulation, models trained one after another (`webnet train all` frees GPU memory between models). On Windows 11 run inside WSL Ubuntu with the CUDA-enabled PyTorch wheel, or natively; DataLoader workers are not used, so there are no Windows multiprocessing issues.

## Inference optimisation

* `webnet export --format onnx` — validated against PyTorch on a different batch/sequence shape than used for export (checks dynamic axes).
* `webnet quantize --precision int8|int4` — ONNX Runtime dynamic INT8 / block-wise INT4 weight-only.
* FP16/BF16: `webnet.quantization.cast`; autocast is used automatically on CUDA.
* Embedding LRU cache, length-bucketed batching, lazy component loading, automatic device selection (`WEBNET_DEVICE`), memory-mapped FAISS flat indexes, CPU fallback for everything.
* TensorRT: export ONNX, then `trtexec --onnx=model.onnx --fp16` (optional, not required).

`webnet benchmark` measures P50/P95/P99 latency, QPS, peak RAM/VRAM, model/index size, and the retrieval-quality change from ONNX and INT8.

## Deployment

`docker compose up` serves the API on 127.0.0.1:8000 with the model folder mounted read-only and a persistent index volume; `docker compose --profile crawl run crawler https://site` runs the crawler.

## Security

* **Crawler**: SSRF protection at dial time (private, loopback, link-local, CGNAT, multicast, documentation ranges refused; IPs vetted then dialled directly against DNS rebinding), ports limited to 80/443, redirects re-validated (max 5), credentials-in-URL / punycode / binary extensions / blocklisted domains rejected, robots.txt honoured (403 ⇒ stay out), per-host rate limits and Crawl-delay, per-page and total byte caps.
* **API**: API keys, rate limiting, request validation with size limits, no filesystem paths accepted by `/v1/index`, strict-JSON responses, request IDs and structured logs.
* **Hub**: tokens only from `HF_TOKEN` or the `hf auth login` cache, never written; publishing guard refuses non-evaluated or non-production checkpoints unless `--experimental` (private + banner).
* **Model loading**: Hub repos contain only `configuration_webnet.py` and `modeling_webnet.py` as remote code (PyTorch + transformers imports only). Weights are safetensors. `BM25Index.load` uses pickle — only load index files you created.
