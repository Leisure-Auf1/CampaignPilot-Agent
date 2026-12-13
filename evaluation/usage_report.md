# Clean Candidate Token Usage & Cost Report

- **Mode**: `agentic` (`agentic_llm_used=True`)
- **Provider**: `dashscope` (`workers=8`)
- **Model**: `dashscope:qwen3.8-flash`
- **Total Cases**: `500` (LLM active: `500`, VLM image cases: `62`, resumed: `0`, fallback errors: `0`)
- **Total Model Calls**: `1721` (OK: `1721`, Retries: `0`, Errors: `0`)
- **Total Image Frames Sent to VLM**: `256`
- **Tokens**: `1376856` prompt + `152006` completion = `1528862` total (`3057.7`/case)
- **Latency**: total model time `2494.41s`, run wall time `319.61s` (server startup `0.00s`, server restarts `0`)
- **By Role**: `{"intent_agent": 501, "strategy_agent": 369, "creative_rationale_agent": 500, "vision_describe": 194, "creative_revise": 34, "copy_editor": 33, "creative_fact_check": 38, "vision_contract": 42, "copy_revise": 10}`
- **Provider Billing**: External cloud API (`dashscope` / `dashscope:qwen3.8-flash`); see provider billing console for exact invoice.

## Cost Estimate (Public List Rates)

- **Estimated Input Cost**: `$0.2065 USD` (`1,376,856` prompt tokens @ `$0.15 / 1M` public DashScope `qwen3.8-flash` list rate)
- **Estimated Output Cost**: `$0.0714 USD` (`152,006` completion tokens @ `$0.47 / 1M` public DashScope `qwen3.8-flash` list rate)
- **Estimated Total Cost**: **`$0.2780 USD`**
- **Estimated Cost per Request (500 requests)**: **`$0.000556 USD / request`**
- *Note*: Estimated using DashScope public list pricing for `qwen3.8-flash`; exact invoice depends on provider workspace billing tier and account discounts.
