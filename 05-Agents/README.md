# 05 — Agents: Multi-Step ReAct & Plan-and-Execute on HotpotQA

An end-to-end agentic AI benchmark comparing **single-shot direct answering**, **ReAct tool-calling loops**, and **Plan-and-Execute architectures** with working/episodic memory on multi-hop questions.
Evaluated on [`hotpotqa/hotpot_qa`](https://huggingface.co/datasets/hotpotqa/hotpot_qa) (`distractor` validation split; balanced `bridge` and `comparison` multi-hop QA pairs).
**Headline Result:** On `hotpot_qa` (`distractor`, 14 balanced hard multi-hop questions, GTX 1650 CUDA), **Plan-and-Execute** nearly doubled **ReAct** Token F1 (**0.4347 vs. 0.2450**) while running **5.6× faster** (`8.11 s` vs. `45.28 s/q`), matching the parametric **Direct** baseline on F1 (`0.4388`; `outputs/metrics.json`).

## 1. Dataset Card

| Field | Details |
| :--- | :--- |
| **Source** | Hugging Face Datasets: [`hotpotqa/hotpot_qa`](https://huggingface.co/datasets/hotpotqa/hotpot_qa) (`distractor`) |
| **Split Sizes** | Full dataset: ~90.4K train / 7,405 val (notebook loads `validation[:600]` slice for fast local runs) |
| **Modality / Domain** | Multi-hop English Wikipedia QA paired with 10 context paragraphs (2 gold supporting + 8 distractors) |
| **Ground-Truth Labels** | Short exact-match `answer` string, `type` (`bridge` / `comparison`), `level`, and `supporting_facts` |
| **Key Challenges** | Multi-hop entity linking across documents, distractor noise, malformed tool calls, infinite reasoning loops, and short-answer normalization |

## 2. Theoretical Foundations

### 2.0 Overview

Unlike deterministic **LLM workflows** (fixed graph edges where the model transforms data at a single node), **AI agents** let the LLM dynamically choose actions, invoke external tools, store intermediate observations in memory, and decide when to stop. Effective agent reliability rests on three pillars: **structured tool calling**, **scoped memory**, and **bounded planning/stopping criteria**.

### 2.1 Tool Calling & JSON Schemas

- **How it works:** Exposes external capabilities (`search_wiki`, `calculator`, `save_note`, `read_notes`) with explicit parameter schemas (JSON Schema in API/native tool calling, or regex-parsed `Action: tool[arg]` for lightweight open-weight loops). The runtime validates arguments, executes safely (e.g., AST arithmetic instead of `eval()`), and feeds observations back into context.
- **Advantages:** Grounds answers in real computation/retrieval, eliminates arithmetic guesses, and enables interaction with APIs and databases.
- **Disadvantages:** Small models can emit malformed schemas or hallucinate nonexistent tool names; indirect prompt injection inside tool outputs can hijack control flow.
- **When to use:** Anytime facts live outside weights or deterministic computation is required.

### 2.2 Memory Architectures: Short-Term vs. Long-Term / Episodic

- **Short-Term (Working) Memory:** The active context window holding the current prompt, scratchpad, and recent tool observations. Fast, exact, but strictly bounded by context length.
- **Episodic / Long-Term Memory:** External key-value stores, vector databases, or persistent notes (`save_note` / `read_notes`) capturing intermediate facts or past task trajectories across steps and sessions.
- **Trade-off:** External memory reduces prompt bloat and preserves state across multi-hop plans, while introducing retrieval/staleness errors if notes are written inaccurately.

### 2.3 ReAct vs. Plan-and-Execute & Stopping Criteria

- **ReAct (Reason + Act):** Loops `Thought → Action → Observation` iteratively, adapting on every turn based on tool feedback. *Pros:* flexible under uncertainty. *Cons:* higher token usage, can wander or loop without hard ceilings.
- **Plan-and-Execute:** Generates an explicit multi-step plan upfront (e.g., sub-queries for a bridge question), executes each step via tools, stores notes, and synthesizes a final answer. *Pros:* fewer wasted turns, cleaner decomposition, easier tracing. *Cons:* rigid if an early step invalidates the plan (without re-planning).
- **Stopping Criteria:** Production agents enforce hard `MAX_AGENT_STEPS`, token budgets, wall-clock timeouts, explicit `finish[...]` signals, and duplicate-action cycle detection.

### 2.4 Related Evaluation Concept: `pass@k` vs. `pass^k`

- **`pass@k`** asks whether *at least one* of $k$ independent attempts succeeds (common in code synthesis).
- **`pass^k`** asks whether the agent succeeds reliably on *all* $k$ consecutive trials—far more relevant for real-world tool-calling agents where non-deterministic failures break user trust.

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["HotpotQA Distractor\n(Val Slice)"] --> B["Balanced Bridge /\nComparison Eval Split"]
    A --> C["BM25 Wikipedia\nParagraph Index"]
    B --> D["Direct LLM\n(No-Tools Baseline)"]
    B --> E["ReAct Loop\n(Thought/Action/Obs)"]
    B --> F["Plan-and-Execute\n(2-Step Subqueries)"]
    C --> E
    C --> F
    T["Safe Calculator &\nKey-Value Memory"] --> E
    T --> F
    D --> G["EM / Token F1 / Calls\noutputs/02_eval.png"]
    E --> G
    F --> G
```

## 4. Inputs & Outputs

| Architecture / Variant | Input | Output | Key Metric(s) | Role in Study |
| :--- | :--- | :--- | :--- | :--- |
| Direct (No Tools, Baseline) | Raw question | Short factual answer | EM, Token F1, latency | Parametric memory baseline |
| ReAct Agent | Question + tool guide | Answer + `Thought/Action` trace | EM, Token F1, avg. calls, latency | Dynamic iterative tool-use loop |
| Plan-and-Execute Agent | Question + planner prompt | Answer + plan + memory notes | EM, Token F1, avg. calls, latency | Explicit decomposition + episodic notes |

**Key Design Choices:**
- **Safe AST-based calculator (`safe_calc`):** Eliminates arbitrary code execution risks compared to Python `eval()`.
- **Local BM25 Wikipedia paragraph index:** Makes tool-calling runs 100% reproducible and offline-capable without live search API flakiness or rate limits.
- **Official-style normalization for EM & Token F1:** Lowercases, strips punctuation and articles (`a`, `an`, `the`) so formatting trivia doesn't obscure reasoning gains.

## 5. Complexity, Latency, VRAM & Assumptions

- **Latency Multiplication:** Direct takes 1 LLM call per question; Plan-and-Execute takes ~2 calls (plan + synthesize) + tool lookups; ReAct takes up to `MAX_AGENT_STEPS` + 1 sequential LLM calls.
- **Token Complexity:** ReAct's scratchpad grows linearly with step count $S$, making prompt prefill cost $O(S^2)$ cumulatively across turns unless old observations are summarized.
- **VRAM Footprint:** `Qwen2.5-1.5B-Instruct` uses ~3.1 GB FP16 (~6.2 GB FP32 CPU); BM25 index sits lightly in RAM.
- **Failure Assumptions:** Small 1.5B models occasionally break `Action: tool[arg]` syntax (handled by graceful fallback retrieval); real agents should also use native JSON-schema tool calling and strict retry/fallback limits.

## 6. Experimental Results & Diagnostic Visualizations

> **Executed on:** NVIDIA GeForce GTX 1650 (`cuda`), `SEED = 42`, `eval_size = 14` (balanced `bridge` & `comparison` from HotpotQA `validation[:600]`, all `hard`). Exact values from `outputs/metrics.json`.

| Architecture | Exact Match | Token F1 | Avg. Tool Calls | Avg. Latency (s) |
| :--- | :---: | :---: | :---: | :---: |
| Direct (No Tools) | **0.3571** | **0.4388** | 0.00 | **1.61** |
| ReAct Agent | 0.1429 | 0.2450 | 2.79 | 45.28 |
| Plan-and-Execute | 0.2143 | 0.4347 | 4.86 | 8.11 |

### Why Did X Happen?

- **Why did Plan-and-Execute outperform ReAct by +0.1897 F1 while running 5.6× faster (`8.11 s` vs. `45.28 s`)?** Small 1.5B open-weight models struggle to reliably sustain free-form `Thought / Action / Observation` loops without drifting or hitting format errors. Plan-and-Execute decouples planning (2 concise subqueries) from deterministic execution and memory synthesis—cutting LLM turns and eliminating runaway scratchpads.
- **Why did Direct (No Tools) tie Plan-and-Execute on F1 (`0.4388` vs. `0.4347`) and beat it on EM (`0.3571` vs. `0.2143`)?** HotpotQA draws heavily from famous Wikipedia entities already memorized inside `Qwen2.5-1.5B-Instruct`'s pretraining weights. Adding BM25-retrieved distractor snippets sometimes nudges a 1.5B model toward slightly wordier answers (preserving Token F1 while missing strict Exact Match).
- **Why did Plan-and-Execute make 4.86 tool calls per question?** Each question ran 2 `search_wiki` calls + 2 `save_note` calls + 1 `read_notes` call (minus occasional single-line plans), confirming deterministic episodic memory usage.

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| `outputs/01_eda.png` | Verify balance of `bridge` vs. `comparison` questions, difficulty levels, and lengths. | Ensures eval results aren't skewed toward easier single-hop-like items. | The `validation[:600]` slice is 100% `hard`, dominated by `bridge` questions (~485 vs. ~115 `comparison`), so balanced sampling was essential. |
| `outputs/02_eval.png` | Compare EM/F1 accuracy alongside average tool calls per architecture. | Reveals whether extra tool calls genuinely lift F1 or just add latency. | Structured Plan-and-Execute turns tool calls into strong F1 (0.4347), whereas unguided ReAct loops hurt both F1 (0.2450) and latency on a 1.5B model. |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs:** `EVAL_SIZE` (15 dev / 80+ full), `MAX_AGENT_STEPS` (4–8 hard cap), `top_k` in `search_wiki` (2–3 to avoid flooding scratchpad), `max_new_tokens` per step.
- **Cost & Infinite Loop Prevention:** Always enforce hard step ceilings, token budgets, timeouts, and duplicate-query detection. Log full traces (e.g., OpenTelemetry) for debugging.
- **Safety & Security:** Treat all retrieved text as untrusted data (**indirect prompt injection** defense), sandbox tool execution, and require human-in-the-loop approval before destructive/write actions.
- **Next Steps:** Add a trajectory evaluator (checking whether the agent retrieved HotpotQA's gold `supporting_facts`), test native JSON-schema tool calling with a 7B+ model, and add re-planning on empty observations.

## 8. Interview / Viva Q&A

### Project-Specific Questions

- **Q: Why use AST parsing for `calculator` instead of `eval()`?**
  **A:** `eval()` executes arbitrary Python code and creates a critical injection vulnerability if an LLM (or prompt injection) emits malicious syntax. AST whitelisting permits only safe arithmetic nodes.
- **Q: Why evaluate both Exact Match (EM) and Token F1 on HotpotQA?**
  **A:** EM is brittle against minor phrasing differences (e.g., `"1994"` vs. `"in 1994"`), while Token F1 grants partial credit for overlapping factual tokens.

### General Topic Interview Questions

- **Q: What is the difference between an LLM workflow and an autonomous AI agent?**
  **A:** Workflows have deterministic, hardcoded control flow where the LLM processes data inside fixed steps; agents dynamically choose their own tool calls, loops, and stopping points based on observations.
- **Q: How do you prevent runaway loops and costs in production agents?**
  **A:** Enforce hard `max_steps`/recursion limits, per-session token budgets, wall-clock timeouts, duplicate-action detection, and response caching.
- **Q: What is indirect prompt injection in agents, and how do you mitigate it?**
  **A:** Untrusted external data (emails, web pages, PDFs) embeds instructions that hijack the agent's next tool call; defend with context separation, sandboxed tools, least privilege, and human-in-the-loop gates for write actions.
- **Q: How do short-term (working) memory and episodic/long-term memory differ?**
  **A:** Short-term memory lives inside the bounded context window scratchpad; episodic/long-term memory persists facts or past trajectories in an external KV or vector store across steps and sessions.
- **Q: What is the difference between `pass@k` and `pass^k` for agent evaluation?**
  **A:** `pass@k` measures whether *at least one* of $k$ trials succeeds (great for stateless code gen); `pass^k` measures whether the agent succeeds across *all* $k$ consecutive trials (critical for reliable production tool use).

## 9. Key Terms & Concepts

<table>
  <thead>
    <tr>
      <th>Concept</th>
      <th>Subtype / Variant</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3">Agent Architectures</td>
      <td>Direct LLM Workflow</td>
      <td>Fixed, deterministic call graph without dynamic loops or external tool selection.</td>
    </tr>
    <tr>
      <td>ReAct</td>
      <td>Iterative Thought → Action → Observation loop adapting dynamically to tool outputs.</td>
    </tr>
    <tr>
      <td>Plan-and-Execute</td>
      <td>Separates upfront multi-step planning from sequential tool execution and synthesis.</td>
    </tr>
    <tr>
      <td rowspan="2">Memory Types</td>
      <td>Short-Term (Working)</td>
      <td>Active context window scratchpad holding recent thoughts and tool observations.</td>
    </tr>
    <tr>
      <td>Episodic / Long-Term</td>
      <td>External key-value or vector store persisting intermediate facts across steps/sessions.</td>
    </tr>
    <tr>
      <td rowspan="2">Reliability & Safety</td>
      <td>Stopping Criteria</td>
      <td>Hard step caps, token budgets, timeouts, and finish signals preventing infinite loops.</td>
    </tr>
    <tr>
      <td>Indirect Prompt Injection</td>
      <td>Malicious instructions inside retrieved tool outputs trying to hijack agent actions.</td>
    </tr>
    <tr>
      <td rowspan="2">Agent Evaluation</td>
      <td>Exact Match & Token F1</td>
      <td>Normalized string equality and bag-of-tokens overlap for short factual QA answers.</td>
    </tr>
    <tr>
      <td>pass@k vs pass^k</td>
      <td>At-least-one success vs. consistent reliability across all k independent agent trials.</td>
    </tr>
  </tbody>
</table>

## 10. Setup & Execution

```bash
cd 05-Agents
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```

- **Local vs. Colab:** Auto-detects Colab and uses `cuda` if available else `cpu`. Zero paid search APIs required.
- **Expected artifacts:** `outputs/01_eda.png`, `outputs/02_eval.png`, and `outputs/metrics.json`.
