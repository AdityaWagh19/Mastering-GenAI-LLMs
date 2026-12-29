# 06 — Multimodal (Vision-Language Models)

**Project:** Visual Chart & Data Reasoning with Open-Weight VLMs

## Overview
Evaluates open-weight Vision-Language Models (`Qwen/Qwen2.5-VL-3B-Instruct`, with `Qwen/Qwen2-VL-2B-Instruct` fallback) on [`HuggingFaceM4/ChartQA`](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) — real bar, line, and pie charts paired with human-authored and augmented QA.

Strategies compared in separate cells:
1. **Baseline:** Direct Visual Prompting (concise answer only)
2. **Chain-of-Thought Visual Prompting:** Explicit value reading → calculation → final answer
3. **Structured Output Check:** Exact-match + **Relaxed Accuracy (±5% numeric tolerance)**, the standard ChartQA benchmark metric

## Structure
- `.gitignore` — Excludes venvs, caches, downloaded images/data, and weights
- `requirements.txt` — Python dependencies for local or Colab execution
- `walkthrough.ipynb` — Complete 8-step notebook (`SEED = 42`, local-first + Colab-ready)

## Quickstart (Local)
```bash
python -m venv .venv
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```

> **Hardware tip:** `Qwen2.5-VL-3B-Instruct` runs comfortably on an 8–16 GB CUDA GPU (or free Colab T4). For local CPU sanity checks, keep `FAST_DEV_RUN = True` and `EVAL_SIZE = 10`.

## Outputs
- `outputs/01_eda.png` — Chart image resolution distribution, question lengths, and answer type breakdown
- `outputs/02_eval.png` — Exact vs. Relaxed (±5%) accuracy comparing Direct vs. CoT visual prompting
- `outputs/metrics.json` — Benchmark scores and metadata
