# 03 — RAG (Retrieval-Augmented Generation)

**Project:** Hybrid RAG Pipeline with Reranking & IR Evaluation on Scientific Literature

## Overview
An end-to-end RAG benchmark on [`allenai/scifact`](https://huggingface.co/datasets/allenai/scifact) (~5,183 scientific abstracts + labeled claims with gold evidence documents). Unlike toy RAG demos, this notebook evaluates every retrieval stage with real Information Retrieval metrics: **Recall@K**, **MRR**, and **NDCG@10**.

Stages compared in separate cells:
1. **Baseline:** Dense retrieval (`BAAI/bge-small-en-v1.5` + `FAISS`)
2. **Sparse:** BM25 lexical retrieval (`rank-bm25`)
3. **Hybrid:** Reciprocal Rank Fusion (Dense + BM25)
4. **Reranked:** Cross-encoder reranking (`BAAI/bge-reranker-base`)
5. **Generation:** Grounded answer synthesis using top-k retrieved abstracts

## Structure
- `.gitignore` — Excludes venvs, vector stores (`*.faiss`, `chroma_db/`), caches, and data
- `requirements.txt` — Python dependencies for local or Colab execution
- `walkthrough.ipynb` — Complete 8-step notebook (`SEED = 42`, local-first + Colab-ready)

## Quickstart (Local)
```bash
python -m venv .venv
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```

## Outputs
- `outputs/01_eda.png` — Corpus abstract lengths, claim lengths, and evidence counts
- `outputs/02_eval.png` — Recall@5, MRR, and NDCG@10 across Dense, BM25, Hybrid, and Reranked
- `outputs/metrics.json` — IR evaluation table & metadata
