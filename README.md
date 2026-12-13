# Hybrid Multimodal Campaign Decision Agent (`v7`)

[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%20%E2%80%93%203.12-blue.svg)](#1-quickstart-setup)
[![Zero External HTTP Deps](https://img.shields.io/badge/runtime-stdlib%20urllib-green.svg)](#3-universal-multimodal-provider-adapter)
[![Exact Decimal Guardrails](https://img.shields.io/badge/math-integer--cent%20Decimal-orange.svg)](#2-architecture--8-node-stategraph)

Built for **HackerRank Orchestrate (December 2026)**, this repository implements a standalone, zero-external-HTTP-dependency multimodal agentic campaign decision engine. It combines LLM/VLM reasoning with deterministic integer-cent (`Decimal`) budget guardrails, strict `as_of` temporal evidence isolation, prompt-injection quarantine, Pillow/OpenCV visual & video keyframe inspection, and an independent fail-closed post-plan auditor.

> **Note:** Competition datasets (`dataset/`), media assets (`media/`), formal case IDs, and raw execution traces are intentionally excluded from this public portfolio repository. All unit and integration tests run 100% offline using synthetic fixtures and local mock HTTP servers.

---

## 1. Quickstart Setup

- **Python**: 3.10 – 3.12 (no LangGraph or heavy orchestration framework required; uses Python stdlib `urllib.request` + lightweight image/numeric dependencies).
- **Install dependencies**:

```bash
python -m pip install -r requirements.txt
```

### Run Offline Test Suite

```bash
# Run provider, guardrail, budget, metric, and audit unit tests
PYTHONDONTWRITEBYTECODE=1 python -B -X utf8 -m unittest test_v4.py test_v5.py test_v6.py test_v7_providers.py -v

# Run offline vision, architecture, and crash-resume fault-tolerance tests
PYTHONDONTWRITEBYTECODE=1 python -B -X utf8 test_clean_candidate.py
```

---

## 2. Architecture & 8-Node `StateGraph`

The decision pipeline (`graph_runtime.py` + `decision_agent.py`) executes a deterministic 8-node `StateGraph` per request, separating untrusted natural-language inputs from verified SQLite/CSV ground truth:

```mermaid
flowchart LR
    A["1. as_of SQLite Snapshot<br/>(source.py / evidence.py)"] --> B["2. Prompt-Injection Quarantine<br/>(policy.py)"]
    B --> C["3. Intent & Vision Agents<br/>(intent_agent.py + vision_agent.py)"]
    C --> D["4. Integer-Cent Guardrails<br/>(funding.py + guardrails/budget.py)"]
    D --> E["5. Decision & A/B Planner<br/>(decision_agent.py + guardrails/planner.py)"]
    E --> F["6. Independent Audit Loop<br/>(guardrails/audit.py, up to 3 rounds)"]
    F -->|"Repairs needed"| E
    F -->|"Verified"| G["7. Fail-Closed Release Gate<br/>(evaluate.py / check_submission.py)"]
    G --> H["8. 8-Column CSV Report<br/>(report.py)"]
```

### Key Engineering Guarantees

- **Strict `as_of` Cutoff Filtering (`evidence.py`, `source.py`, `guardrails/retrieval.py`)**: All historical delivery records, campaign briefs, and `ab_tests.sqlite` comparisons are filtered strictly to `<= as_of` to prevent future data leakage.
- **Prompt-Injection Quarantine (`policy.py`)**: Separates untrusted user/creative text from policy-authorized budget, market, audience, and channel constraints, scrubbing credentials from all exceptions and telemetry.
- **Multimodal Vision & Video Inspection (`vision_agent.py`)**: Inspects static creative images (Pillow, EXIF orientation-aware, `<=1024px` scaling) and video keyframes (OpenCV `cv2` BGR-to-RGB conversion, black-frame auto-skip, timestamp alignment with `video_segment_metrics.sqlite`, guaranteed `VideoCapture.release()`).
- **Exact Integer-Cent `Decimal` Guardrails (`funding.py`, `guardrails/budget.py`)**: Enforces market/audience/channel eligibility, natural-language spending caps (proportional, per-channel, reserve semantics), and exact budget conservation (`sum(allocations) + unallocated_budget_usd == remaining_budget_usd`).
- **3-Round Self-Correction & Fail-Closed Release Gate (`guardrails/audit.py`, `evaluate.py`, `check_submission.py`)**: Independently recomputes primary/secondary metrics (`metrics.py`), verifies completed vs. proposed A/B comparisons, and validates the final 8-column UTF-8 LF `output.csv` contract.

---

## 3. Universal Multimodal Provider Adapter

`llm_runtime.py` implements a zero-dependency multimodal LLM/VLM client (`UniversalMultimodalClient`) supporting OpenAI-compatible, Google Gemini native REST, Anthropic Claude native REST, and offline local CUDA `llama.cpp` servers:

| Provider (`--provider`) | API Protocol | Default Base URL | Default API Key Env Var |
|---|---|---|---|
| `openai` | OpenAI `/chat/completions` | `https://api.openai.com/v1` | `OPENAI_API_KEY` |
| `dashscope` / `aliyun` | OpenAI `/chat/completions` (`enable_thinking=False`) | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `DASHSCOPE_API_KEY` |
| `gemini` | Google Gemini Native REST (`:generateContent`) | `https://generativelanguage.googleapis.com/v1beta` | `GEMINI_API_KEY` / `GOOGLE_API_KEY` |
| `anthropic` | Anthropic Native REST (`/messages`) | `https://api.anthropic.com/v1` | `ANTHROPIC_API_KEY` |
| `deepseek` | OpenAI `/chat/completions` | `https://api.deepseek.com/v1` | `DEEPSEEK_API_KEY` |
| `zhipu` | OpenAI `/chat/completions` | `https://open.bigmodel.cn/api/paas/v4` | `ZHIPU_API_KEY` |
| `moonshot` / `kimi` | OpenAI `/chat/completions` | `https://api.moonshot.cn/v1` | `MOONSHOT_API_KEY` |
| `openrouter` | OpenAI `/chat/completions` | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` |
| `siliconflow` | OpenAI `/chat/completions` | `https://api.siliconflow.cn/v1` | `SILICONFLOW_API_KEY` |
| `vllm` | OpenAI `/chat/completions` | `http://127.0.0.1:8000/v1` | `VLLM_API_KEY` *(optional)* |
| `ollama` | OpenAI `/chat/completions` | `http://127.0.0.1:11434/v1` | `OLLAMA_API_KEY` *(optional)* |
| `openai-compatible` | OpenAI `/chat/completions` | `--base-url` / `LLM_BASE_URL` | `LLM_API_KEY` / `OPENAI_API_KEY` |
| `local` | Local CUDA `llama.cpp` server | `http://127.0.0.1:18659/v1` | *(none — offline)* |

---

## 4. CLI Usage Examples

> **Dataset Note:** Running `main.py` end-to-end on a dataset requires providing `--data-dir` and `--requests` pointing to your local dataset directory.

```bash
# DashScope (Qwen3.8-Flash) with 8 concurrent workers & crash-safe --resume
export DASHSCOPE_API_KEY="<your-dashscope-api-key>"
python -B -X utf8 main.py \
  --mode agentic \
  --provider dashscope \
  --model qwen3.8-flash \
  --workers 8 \
  --data-dir /path/to/dataset \
  --requests /path/to/dataset/marketing_requests.csv \
  --out ./out_release \
  --resume

# OpenAI
export OPENAI_API_KEY="<your-key>"
python -B -X utf8 main.py --mode agentic --provider openai --model gpt-4o-mini \
  --workers 8 --data-dir /path/to/dataset --requests /path/to/dataset/marketing_requests.csv --out ./out_openai

# Google Gemini (Native REST)
export GEMINI_API_KEY="<your-key>"
python -B -X utf8 main.py --mode agentic --provider gemini --model gemini-2.5-flash \
  --workers 8 --data-dir /path/to/dataset --requests /path/to/dataset/marketing_requests.csv --out ./out_gemini

# Anthropic Claude (Native REST)
export ANTHROPIC_API_KEY="<your-key>"
python -B -X utf8 main.py --mode agentic --provider anthropic --model claude-3-5-haiku-latest \
  --workers 4 --data-dir /path/to/dataset --requests /path/to/dataset/marketing_requests.csv --out ./out_claude

# Offline Local CUDA llama.cpp Fallback (zero external API calls)
python -B -X utf8 main.py --mode agentic --provider local \
  --vlm-dir ./.model-cache/vlm --data-dir /path/to/dataset --requests /path/to/dataset/marketing_requests.csv --out ./out_local

# Validate generated output.csv against the 8-column schema contract
python -B -X utf8 check_submission.py --requests /path/to/dataset/marketing_requests.csv --output ./out_release/output.csv
```

---

## 5. Verified Engineering Benchmark (`v7`)

Full 500-case evaluation run on `dashscope:qwen3.8-flash` (`--workers 8`, see [evaluation/usage_report.md](evaluation/usage_report.md)):

| Metric | Verified Result |
|---|---|
| **Total Scored Cases** | `500` (`62` visual/video cases, `256` frames sent to VLM) |
| **Wall Time / Throughput** | `319.61s` (`0.64s` per case) |
| **Model Call Reliability** | `1,721 / 1,721` OK calls (`0` retries, `0` errors, `0` fallbacks) |
| **Token Consumption** | `1,376,856` prompt + `152,006` completion = `1,528,862` total (`3,057.7` / case) |
| **Estimated API Cost** | **`$0.2780 USD`** total / **`$0.000556 USD`** per request *(public list rates)* |
| **Budget Conservation** | `500 / 500` exact integer-cent `Decimal` conservation |
| **Offline Verification** | `37 / 37` worked samples & `270 / 270` metrics verified |
