# 01 — LLM Fundamentals

**Project:** Tokenization, Embedding Geometry & Decoding Strategy Lab

## Overview
An end-to-end, self-contained walkthrough exploring the three foundational mechanics of modern LLMs using real Wikipedia text from [`Salesforce/wikitext`](https://huggingface.co/datasets/Salesforce/wikitext):
1. **Tokenization** — Compare `tiktoken` (`cl100k_base`) vs. open-weight Hugging Face tokenizers on fertility (tokens/word), compression ratio, and subword boundaries.
2. **Embeddings** — Encode WikiText sections with `sentence-transformers/all-MiniLM-L6-v2`, visualize semantic geometry (PCA), and inspect cosine-similarity nearest neighbors.
3. **Decoding & Perplexity** — Run `Qwen/Qwen2.5-0.5B` (or `gpt2` fallback) across greedy, temperature, top-k, top-p (nucleus), and beam search decoding, measuring distinct-n diversity and validation perplexity.

## Structure
- `.gitignore` — Excludes venvs, caches, data, weights, and checkpoints
- `requirements.txt` — Python dependencies for local or Colab execution
- `walkthrough.ipynb` — Complete 8-step notebook (`SEED = 42`, local-first + Colab-ready)

## Quickstart (Local)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```

## Quickstart (Google Colab)
Open `walkthrough.ipynb` in Colab. Step 2 automatically detects Colab and installs dependencies.

## Outputs
Running the notebook exports:
- `outputs/01_eda.png` — Line/token length & section category distributions
- `outputs/02_eval.png` — Tokenizer fertility, embedding PCA, and decoding diversity/latency comparison
- `outputs/metrics.json` — Summary metrics across tokenization, retrieval, decoding, and perplexity
