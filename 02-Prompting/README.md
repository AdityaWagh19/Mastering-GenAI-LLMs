# 02 — Prompting

**Project:** Prompting Strategy Benchmark — Zero-Shot vs. Few-Shot vs. Chain-of-Thought

## Overview
A controlled, reproducible benchmark on [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) comparing how prompting techniques affect multi-step reasoning accuracy using an open-weight local LLM (`Qwen/Qwen2.5-3B-Instruct` with `1.5B` fallback option or optional API adapter).

Strategies evaluated in separate notebook cells:
1. **Zero-Shot** (baseline)
2. **Few-Shot** (3 curated exemplars)
3. **Chain-of-Thought (CoT)** (step-by-step reasoning)
4. **Self-Consistency CoT** (majority voting across multiple sampled reasoning paths)

## Structure
- `.gitignore` — Excludes venvs, caches, data, weights, and checkpoints
- `requirements.txt` — Python dependencies for local or Colab execution
- `walkthrough.ipynb` — Complete 8-step notebook (`SEED = 42`, local-first + Colab-ready)

## Quickstart (Local)
```bash
python -m venv .venv
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```

## Optional API Configuration
Open-weight local inference is the default. To compare against an API model, set `OPENAI_API_KEY` or `GEMINI_API_KEY` in a local `.env` file or Colab Secrets — never hardcode keys in the notebook.

## Outputs
- `outputs/01_eda.png` — Problem length & reasoning step distributions
- `outputs/02_eval.png` — Accuracy & latency comparison across prompting strategies
- `outputs/metrics.json` — Exact-match accuracy, error rates, and latency per strategy
