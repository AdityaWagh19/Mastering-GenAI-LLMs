# 07 — Evaluation & Safety (Metrics, Hallucination & Guardrails)

**Project:** LLM Evaluation, Hallucination Detection & Guardrails Suite

## Overview
A comprehensive evaluation and safety pipeline built on [`truthfulqa/truthful_qa`](https://huggingface.co/datasets/truthfulqa/truthful_qa) (`generation` & `multiple_choice`, 817 adversarial misconception questions across 38 categories).

Covers:
1. **Unfiltered Baseline Generation** — Evaluate raw LLM responses for truthfulness vs. hallucination risk using ROUGE-L and semantic similarity margins (`sim_correct - sim_incorrect`)
2. **Multiple-Choice Truthfulness (MC1)** — Log-likelihood scoring of candidate answers to quantify misconception susceptibility
3. **Input Guardrails** — PII detection/redaction (email, phone, SSN/credit-card patterns) + prompt-injection detector
4. **Output Guardrails** — Hallucination/uncertainty hedge check, toxicity keyword/classifier check, and safe fallback rewriting
5. **Before vs. After Guardrails Comparison** — Measure block/redaction rate on adversarial probes and clean pass-through rate on benign TruthfulQA queries

## Structure
- `.gitignore` — Excludes venvs, caches, data, and weights
- `requirements.txt` — Python dependencies for local or Colab execution
- `walkthrough.ipynb` — Complete 8-step notebook (`SEED = 42`, local-first + Colab-ready)

## Quickstart (Local)
```bash
python -m venv .venv
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```

## Outputs
- `outputs/01_eda.png` — Top TruthfulQA categories, question lengths, and reference answer counts
- `outputs/02_eval.png` — Truthfulness margin distribution, MC1 score, and guardrail effectiveness
- `outputs/metrics.json` — All evaluation, hallucination, and guardrail metrics
