# 04 — Fine-Tuning (LoRA & QLoRA)

**Project:** Instruction Fine-Tuning Ablation — Base vs. LoRA vs. QLoRA

## Overview
A clean, reproducible instruction-tuning benchmark on [`databricks/databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (15,011 human-written instruction-response pairs across 8 categories). Compares:
1. **Base Model Baseline** (zero-shot validation perplexity & ROUGE-L)
2. **LoRA** (parameter-efficient low-rank adapters, FP16/BF16 on GPU or FP32 fallback on CPU)
3. **QLoRA** (4-bit NF4 quantized base weights with `bitsandbytes` when running on CUDA Linux/Colab; automatically skipped with a clear notice on CPU/unsupported platforms)

## Structure
- `.gitignore` — Excludes venvs, caches, data, checkpoints, and LoRA adapter weights (`*.safetensors`, `*.bin`, `outputs/adapters/`)
- `requirements.txt` — Python dependencies (with platform-safe `bitsandbytes` marker for Windows local compatibility)
- `walkthrough.ipynb` — Complete 8-step notebook (`SEED = 42`, local-first + Colab-ready)

## Quickstart (Local)
```bash
python -m venv .venv
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```

> **Note for local runs:** Full LoRA/QLoRA runs are fastest on a CUDA GPU (or free Colab T4). `FAST_DEV_RUN = True` uses a compact stratified subset so you can verify the pipeline locally on CPU/small GPU first.

## Outputs
- `outputs/01_eda.png` — Task category balance & prompt/response token lengths
- `outputs/02_eval.png` — Base vs. LoRA vs. QLoRA perplexity, ROUGE-L, and trainable parameter / VRAM comparison
- `outputs/metrics.json` — Training configs, metrics, and metadata
