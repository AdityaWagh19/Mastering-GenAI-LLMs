# 05 — Agents (Tool Calling, Memory & Planning)

**Project:** Multi-Step ReAct & Plan-and-Execute Agent on HotpotQA

## Overview
Evaluates autonomous agent patterns on [`hotpotqa/hotpot_qa`](https://huggingface.co/datasets/hotpotqa/hotpot_qa) (`distractor` validation split) — multi-hop questions that require chaining facts across multiple Wikipedia paragraphs.

Compares three architectures in separate cells:
1. **Direct Single-Shot LLM** (no tools baseline)
2. **ReAct Agent** (Thought → Action → Observation loop with `search_wiki`, `calculator`, and `save_note`/`read_notes` memory tools)
3. **Plan-and-Execute Agent** (explicit decomposition plan + step-by-step tool execution + episodic scratchpad memory)

## Structure
- `.gitignore` — Excludes venvs, caches, data, local DBs, and weights
- `requirements.txt` — Python dependencies for local or Colab execution
- `walkthrough.ipynb` — Complete 8-step notebook (`SEED = 42`, local-first + Colab-ready)

## Quickstart (Local)
```bash
python -m venv .venv
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```

## Outputs
- `outputs/01_eda.png` — Question type (`bridge` vs `comparison`), difficulty level, and context counts
- `outputs/02_eval.png` — Exact Match, Token F1, and avg. tool calls per architecture
- `outputs/metrics.json` — Summary metrics & agent traces metadata
