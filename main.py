"""Production CLI runner for Clean-Room Unified Agentic Campaign Decision System (v7).

Supports:
- Universal multimodal LLM/VLM providers (OpenAI, DashScope/Aliyun, Gemini, Anthropic,
  DeepSeek, Zhipu, Moonshot/Kimi, OpenRouter, SiliconFlow, vLLM, Ollama, Pi models.json,
  and local CUDA llama.cpp fallback)
- Generic input CSV via --requests <csv_path> (defaults to sample_marketing_requests.csv)
- Safe thread-pool concurrency (--workers N) for cloud APIs with per-thread SQLite isolation
- Per-case exception isolation, JSONL checkpointing (progress.jsonl), and --resume
- Automatic single retry + llama-server crash detection & auto-restart (local mode)
- Safe compliant fallback row on extreme per-case failure (never aborts a 500-case batch)
- Atomic output.csv assembly (UTF-8 LF, exact input case_id order) + evaluation.md & usage_report.md
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import traceback
from typing import Any

import source
from decision_agent import build_graph
from evaluate import FIELDS, check, compact, score
from llm_runtime import (
    DEFAULT_PORT,
    LocalAgentClient,
    LocalVLMServer,
    ToolsOnlyClient,
    UniversalMultimodalClient,
    resolve_provider_config,
    scrub_secrets,
)


def _result_to_csv_dict(result: dict[str, Any]) -> dict[str, Any]:
    return {k: (compact(result[k]) if k.endswith("_json") else result[k]) for k in FIELDS}


def _load_progress_checkpoint(progress_path: Path, valid_case_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Load completed status=='ok' records from progress.jsonl, tolerating a truncated trailing line."""
    done: dict[str, dict[str, Any]] = {}
    if not progress_path.is_file():
        return done
    with progress_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                # Tolerate partial write from an abrupt process kill
                continue
            cid = rec.get("case_id")
            if (
                cid in valid_case_ids
                and rec.get("status") == "ok"
                and isinstance(rec.get("row"), dict)
                and set(FIELDS) <= set(rec["row"])
            ):
                done[cid] = rec
    return done


def _append_jsonl_durable(path: Path, obj: dict[str, Any]):
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(compact(obj) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _build_safe_fallback_result(
    db: source.Sample,
    q: dict[str, Any],
    err_msg: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct a schema-valid, budget-conserving hold row if agentic execution fails twice."""
    try:
        import decision_agent as _da

        tools_client = ToolsOnlyClient()
        tools_app = _da.build_graph(db, tools_client, recovery_hold=True)
        s = tools_app.invoke({"request": q})
        res = s["result"]
        check(s["case"], res)
        return res, s["telemetry"]
    except Exception:
        budget = round(float(q["budget_usd"]), 2)
        minimal = {
            "case_id": q["case_id"],
            "allocations_json": [],
            "unallocated_budget_usd": budget,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [
                {"source_id": q["case_id"], "detail": f"USD {q['budget_usd']} as of {q['as_of']}"},
                {"source_id": q["campaign_id"], "detail": "fallback reference"},
            ],
            "rationale": f"Conservative hold of USD {budget:g} after runtime failure. Review before release.",
        }
        return minimal, ToolsOnlyClient().case_summary(q["case_id"])


def _merge_usage_summary(
    records_by_id: dict[str, dict[str, Any]],
    batch: list[dict[str, Any]],
    *,
    mode: str,
    provider_name: str,
    default_model_name: str,
    workers: int,
    total_wall: float,
    server_startup: float,
    server_restarts: int,
) -> dict[str, Any]:
    total_calls = 0
    ok_calls = 0
    retry_calls = 0
    error_calls = 0
    total_images = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_latency_ms = 0.0
    by_role: dict[str, int] = {}
    cases_with_llm = 0
    cases_with_vlm = 0
    fallback_cases = 0
    model_name = default_model_name
    detected_provider = provider_name

    for q in batch:
        rec = records_by_id[q["case_id"]]
        if rec.get("status") != "ok":
            fallback_cases += 1
        tel = rec.get("telemetry") or {}
        if tel.get("model") and tel.get("agentic_llm_used"):
            model_name = tel["model"]
        if tel.get("provider") and tel.get("agentic_llm_used"):
            detected_provider = tel["provider"]
        if tel.get("agentic_llm_used"):
            cases_with_llm += 1
        if int(tel.get("image_calls", 0)) > 0:
            cases_with_vlm += 1
        total_calls += int(tel.get("calls", 0))
        ok_calls += int(tel.get("ok_calls", 0))
        retry_calls += int(tel.get("retry_calls", 0))
        error_calls += int(tel.get("error_calls", 0))
        total_images += int(tel.get("image_calls", 0))
        prompt_tokens += int(tel.get("prompt_tokens", 0))
        completion_tokens += int(tel.get("completion_tokens", 0))
        total_latency_ms += float(tel.get("total_latency_ms", 0.0))
        for role, cnt in (tel.get("by_role") or {}).items():
            by_role[role] = by_role.get(role, 0) + int(cnt)

    return {
        "mode": mode,
        "provider": detected_provider,
        "workers": workers,
        "agentic_llm_used": cases_with_llm > 0,
        "model": model_name,
        "cases_run": len(batch),
        "cases_with_llm": cases_with_llm,
        "cases_with_vlm_images": cases_with_vlm,
        "fallback_cases": fallback_cases,
        "total_calls": total_calls,
        "ok_calls": ok_calls,
        "retry_calls": retry_calls,
        "error_calls": error_calls,
        "total_images": total_images,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "total_latency_ms": round(total_latency_ms, 2),
        "total_wall_seconds": round(total_wall, 2),
        "server_startup_seconds": round(server_startup, 3),
        "server_restarts": server_restarts,
        "estimated_api_cost_usd": 0.0 if detected_provider in ("local", "tools_only") else None,
        "by_role": by_role,
    }


def run_batch(
    out_dir: Path,
    *,
    requests_path: Path | None = None,
    data_dir: Path | None = None,
    vlm_dir: Path | None = None,
    mode: str = "agentic",
    port: int = DEFAULT_PORT,
    resume: bool = False,
    timeout_s: float = 90.0,
    run_llm_coverage: bool = False,
    force_vlm_describe: bool = False,
    provider: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    api_key_env: str | None = None,
    pi_models_json: Path | None = None,
    pi_provider: str | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ev = out_dir / "evaluation"
    ev.mkdir(parents=True, exist_ok=True)

    progress_path = out_dir / "progress.jsonl"
    errors_path = ev / "errors.jsonl"

    t_start = time.perf_counter()
    db = source.Sample(data_dir=data_dir, requests_path=requests_path)
    batch = list(db.batch)
    valid_ids = {q["case_id"] for q in batch}

    if resume:
        completed = _load_progress_checkpoint(progress_path, valid_ids)
    else:
        completed = {}
        if progress_path.exists():
            progress_path.unlink()
        if errors_path.exists():
            errors_path.unlink()

    resumed_count = len(completed)
    pending = [q for q in batch if q["case_id"] not in completed]
    if resume:
        print(
            f"[resume] Loaded {resumed_count}/{len(batch)} completed cases from {progress_path}; remaining={len(pending)}",
            flush=True,
        )

    provider_cfg = (
        resolve_provider_config(
            provider=provider,
            base_url=base_url,
            model=model,
            api_key_env=api_key_env,
            pi_models_json=pi_models_json,
            pi_provider=pi_provider,
            vlm_dir=vlm_dir,
        )
        if mode == "agentic"
        else None
    )

    is_cloud = provider_cfg is not None and provider_cfg.api_style != "local"
    need_server = mode == "agentic" and not is_cloud and len(pending) > 0
    server = LocalVLMServer(port=port, vlm_dir=vlm_dir) if need_server else None
    effective_workers = max(1, int(workers)) if (is_cloud or mode == "tools_only") else 1
    secrets_to_scrub: tuple[str, ...] = (
        (provider_cfg.api_key,) if (provider_cfg is not None and provider_cfg.api_key) else ()
    )

    worker_dbs: list[source.Sample] = []
    io_lock = threading.Lock()
    tls = threading.local()

    try:
        if mode == "agentic" and is_cloud and provider_cfg is not None:
            client: Any = UniversalMultimodalClient(provider_cfg, timeout_s=timeout_s)
            provider_name = provider_cfg.provider
            default_model_name = provider_cfg.display_model()
        elif server is not None:
            server.start()
            client = LocalAgentClient(port=port, timeout_s=timeout_s)
            provider_name = "local"
            default_model_name = "Qwen3VL-2B-Instruct-Q4_K_M + mmproj-Q8_0 (llama.cpp CUDA)"
        elif mode == "agentic":
            client = LocalAgentClient(port=port, timeout_s=timeout_s)
            provider_name = "local"
            default_model_name = "Qwen3VL-2B-Instruct-Q4_K_M + mmproj-Q8_0 (llama.cpp CUDA)"
        else:
            client = ToolsOnlyClient()
            provider_name = "tools_only"
            default_model_name = "none (explicit tools_only self-check)"

        main_app = build_graph(
            db,
            client,
            force_vlm_describe=force_vlm_describe,
            run_llm_coverage=run_llm_coverage,
        )

        def _get_worker_db_and_app() -> tuple[source.Sample, Any]:
            if effective_workers == 1:
                return db, main_app
            w_db = getattr(tls, "db", None)
            w_app = getattr(tls, "app", None)
            if w_db is None or w_app is None:
                w_db = source.Sample(data_dir=db.data_dir, requests_path=db.requests_path)
                w_app = build_graph(
                    w_db,
                    client,
                    force_vlm_describe=force_vlm_describe,
                    run_llm_coverage=run_llm_coverage,
                )
                tls.db = w_db
                tls.app = w_app
                with io_lock:
                    worker_dbs.append(w_db)
            return w_db, w_app

        def _execute_one(q: dict[str, Any]) -> dict[str, Any]:
            cid = q["case_id"]
            t_c = time.perf_counter()
            w_db, w_app = _get_worker_db_and_app()
            record: dict[str, Any] | None = None
            last_exc: Exception | None = None

            for attempt_run in range(1, 3):
                try:
                    if server is not None:
                        server.ensure_healthy()
                    s = w_app.invoke({"request": q})
                    result = s["result"]
                    check(s["case"], result)
                    dt_c = round(time.perf_counter() - t_c, 2)
                    tel = s["telemetry"]
                    trace_entry = {
                        "case_id": cid,
                        "cutoff": q["as_of"],
                        "brief_id": q["campaign_id"],
                        "mode": mode,
                        "provider": tel.get("provider", provider_name),
                        "agentic_llm_used": tel["agentic_llm_used"],
                        "intent": s.get("intent"),
                        "llm_budget_audit": s.get("llm_budget_audit"),
                        "policy_audit": (s.get("opinion") or {}).get("policy_audit"),
                        "agent_choice": s.get("agent_choice"),
                        "audit_history": s.get("audit_history"),
                        "report_audit": s.get("report_audit"),
                        "findings": s.get("findings"),
                        "telemetry": tel,
                        "visual_verdicts": [
                            {"delivery_id": o["metric"]["delivery_id"], "verdicts": o.get("visual_verdicts", [])}
                            for o in s["options"]
                            if o.get("visual_verdicts")
                        ],
                        "vlm_observations": [
                            {
                                "delivery_id": o["metric"]["delivery_id"],
                                "assets": [
                                    {"path": a["path"], "observations": a.get("visual_observations", [])}
                                    for a in o.get("assets", [])
                                    if a.get("visual_observations")
                                ],
                            }
                            for o in s["options"]
                            if any(a.get("visual_observations") for a in o.get("assets", []))
                        ],
                    }
                    record = {
                        "case_id": cid,
                        "status": "ok",
                        "attempt_run": attempt_run,
                        "wall_s": dt_c,
                        "row": _result_to_csv_dict(result),
                        "telemetry": tel,
                        "trace": trace_entry,
                        "error": None,
                    }
                    break
                except Exception as exc:
                    last_exc = exc
                    safe_err = scrub_secrets(str(exc), secrets_to_scrub)
                    safe_tb = scrub_secrets(traceback.format_exc(), secrets_to_scrub)
                    with io_lock:
                        _append_jsonl_durable(
                            errors_path,
                            {
                                "case_id": cid,
                                "attempt_run": attempt_run,
                                "error": safe_err,
                                "traceback": safe_tb,
                            },
                        )
                    if server is not None:
                        try:
                            if not server.is_alive():
                                print(
                                    f"[self-heal] llama-server unhealthy on {cid} (attempt {attempt_run}); restarting...",
                                    flush=True,
                                )
                                server.restart()
                        except Exception as restart_exc:
                            with io_lock:
                                _append_jsonl_durable(
                                    errors_path,
                                    {
                                        "case_id": cid,
                                        "attempt_run": attempt_run,
                                        "restart_error": scrub_secrets(str(restart_exc), secrets_to_scrub),
                                    },
                                )

            if record is None:
                safe_err = scrub_secrets(str(last_exc), secrets_to_scrub)
                with io_lock:
                    client.fallback_count += 1
                dt_c = round(time.perf_counter() - t_c, 2)
                fb_result, fb_tel = _build_safe_fallback_result(w_db, q, safe_err)
                record = {
                    "case_id": cid,
                    "status": "fallback_error",
                    "attempt_run": 2,
                    "wall_s": dt_c,
                    "row": _result_to_csv_dict(fb_result),
                    "telemetry": fb_tel,
                    "trace": {
                        "case_id": cid,
                        "cutoff": q["as_of"],
                        "brief_id": q["campaign_id"],
                        "mode": mode,
                        "provider": provider_name,
                        "agentic_llm_used": False,
                        "error": safe_err,
                        "telemetry": fb_tel,
                    },
                    "error": safe_err,
                }
            return record

        done_pending = 0
        if effective_workers == 1:
            for q in pending:
                record = _execute_one(q)
                done_pending += 1
                completed[record["case_id"]] = record
                _append_jsonl_durable(progress_path, record)
                if done_pending % 10 == 0 or done_pending == len(pending):
                    tel = record["telemetry"]
                    print(
                        f"[{len(completed)}/{len(batch)}] {record['case_id']} {record['wall_s']:.2f}s ({record['status']}) | "
                        f"calls={tel.get('calls', 0)} imgs={tel.get('image_calls', 0)} "
                        f"tok={tel.get('prompt_tokens', 0)}+{tel.get('completion_tokens', 0)}",
                        flush=True,
                    )
        else:
            with ThreadPoolExecutor(max_workers=effective_workers) as pool:
                fut_map = {pool.submit(_execute_one, q): q["case_id"] for q in pending}
                for fut in as_completed(fut_map):
                    record = fut.result()
                    with io_lock:
                        done_pending += 1
                        completed[record["case_id"]] = record
                        _append_jsonl_durable(progress_path, record)
                        if done_pending % 10 == 0 or done_pending == len(pending):
                            tel = record["telemetry"]
                            print(
                                f"[{len(completed)}/{len(batch)}] {record['case_id']} {record['wall_s']:.2f}s ({record['status']}) | "
                                f"calls={tel.get('calls', 0)} imgs={tel.get('image_calls', 0)} "
                                f"tok={tel.get('prompt_tokens', 0)}+{tel.get('completion_tokens', 0)}",
                                flush=True,
                            )

        # Atomic assembly of output.csv strictly in input case_id order
        tmp_csv = out_dir / "output.csv.tmp"
        final_csv = out_dir / "output.csv"
        with tmp_csv.open("w", encoding="utf-8", newline="") as f_out:
            writer = csv.writer(f_out, lineterminator="\n")
            writer.writerow(FIELDS)
            for q in batch:
                row_dict = completed[q["case_id"]]["row"]
                writer.writerow([row_dict[k] for k in FIELDS])
            f_out.flush()
            os.fsync(f_out.fileno())
        os.replace(tmp_csv, final_csv)

        # Atomic assembly of evaluation/traces.jsonl
        tmp_traces = ev / "traces.jsonl.tmp"
        final_traces = ev / "traces.jsonl"
        with tmp_traces.open("w", encoding="utf-8", newline="") as f_tr:
            for q in batch:
                f_tr.write(compact(completed[q["case_id"]]["trace"]) + "\n")
            f_tr.flush()
            os.fsync(f_tr.fileno())
        os.replace(tmp_traces, final_traces)

        report_rows = score(out_dir, db, requests_batch=batch)
        total_wall = round(time.perf_counter() - t_start, 2)
        usage_summary = _merge_usage_summary(
            completed,
            batch,
            mode=mode,
            provider_name=provider_name,
            default_model_name=default_model_name,
            workers=effective_workers,
            total_wall=total_wall,
            server_startup=server.startup_seconds if server else 0.0,
            server_restarts=server.restart_count if server else 0,
        )
        usage_summary["resumed_cases"] = resumed_count
        usage_summary["newly_executed_cases"] = len(pending)

        per_case_tel = [
            {
                "case_id": q["case_id"],
                "status": completed[q["case_id"]]["status"],
                "wall_s": completed[q["case_id"]]["wall_s"],
                **completed[q["case_id"]]["telemetry"],
            }
            for q in batch
        ]

        (ev / "checks.json").write_text(
            json.dumps(report_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf8", newline="\n"
        )
        (ev / "telemetry.json").write_text(
            json.dumps(
                {
                    "summary": usage_summary,
                    "per_case": per_case_tel,
                    "session_calls": [r.to_dict() for r in client.records],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf8",
            newline="\n",
        )

        ev_lines = [
            f"# Campaign Decision Evaluation ({len(report_rows)} Cases)",
            "",
            f"- Mode: `{mode}` (`agentic_llm_used={usage_summary['agentic_llm_used']}`)",
            f"- Provider: `{usage_summary['provider']}` (`workers={effective_workers}`)",
            f"- Model: `{usage_summary['model']}`",
            f"- Cases evaluated: `{len(report_rows)}` (with real LLM: `{usage_summary['cases_with_llm']}`, with VLM frames: `{usage_summary['cases_with_vlm_images']}`, fallback errors: `{usage_summary['fallback_cases']}`)",
            "",
        ]
        for r in report_rows:
            if r["gold_checked"]:
                ok = r["contract_pass"] and r["allocation"] and r["comparison_fields"] and not r["metric_misses"]
                ev_lines.append(
                    f"- {r['case_id']} {'PASS' if ok else 'REVIEW'} ({r['checked_records']} deliveries): "
                    f"booking={r['allocation']}, metric_misses={len(r['metric_misses'])}/{r['labelled_metrics']}, "
                    f"comparisons={r['comparison_fields']}."
                )
            else:
                st = completed[r["case_id"]]["status"]
                ok = r["contract_pass"] and st == "ok"
                ev_lines.append(
                    f"- {r['case_id']} {'PASS' if ok else 'REVIEW'} ({r['checked_records']} deliveries): "
                    f"contract_pass={r['contract_pass']}, run_status={st}, metrics={r['labelled_metrics']}."
                )
        (ev / "evaluation.md").write_text("\n".join(ev_lines) + "\n", encoding="utf8", newline="\n")

        cost_line = (
            "- **Estimated External API Cost**: `USD 0.00` (`USD 0.00`/request; 100% offline local CUDA GPU inference)."
            if usage_summary["provider"] in ("local", "tools_only")
            else f"- **Provider Billing**: External cloud API (`{usage_summary['provider']}` / `{usage_summary['model']}`); see provider billing console for exact invoice."
        )
        usage_md = [
            "# Clean Candidate Token Usage & Cost Report",
            "",
            f"- **Mode**: `{mode}` (`agentic_llm_used={usage_summary['agentic_llm_used']}`)",
            f"- **Provider**: `{usage_summary['provider']}` (`workers={effective_workers}`)",
            f"- **Model**: `{usage_summary['model']}`",
            f"- **Total Cases**: `{usage_summary['cases_run']}` (LLM active: `{usage_summary['cases_with_llm']}`, VLM image cases: `{usage_summary['cases_with_vlm_images']}`, resumed: `{resumed_count}`, fallback errors: `{usage_summary['fallback_cases']}`)",
            f"- **Total Model Calls**: `{usage_summary['total_calls']}` (OK: `{usage_summary['ok_calls']}`, Retries: `{usage_summary['retry_calls']}`, Errors: `{usage_summary['error_calls']}`)",
            f"- **Total Image Frames Sent to VLM**: `{usage_summary['total_images']}`",
            f"- **Tokens**: `{usage_summary['prompt_tokens']}` prompt + `{usage_summary['completion_tokens']}` completion = `{usage_summary['total_tokens']}` total (`{usage_summary['total_tokens']/max(1,len(batch)):.1f}`/case)",
            f"- **Latency**: total model time `{usage_summary['total_latency_ms']/1000.0:.2f}s`, run wall time `{total_wall:.2f}s` (server startup `{usage_summary['server_startup_seconds']:.2f}s`, server restarts `{usage_summary['server_restarts']}`)",
            f"- **By Role**: `{json.dumps(usage_summary['by_role'], ensure_ascii=False)}`",
            cost_line,
            "",
        ]
        (ev / "usage_report.md").write_text("\n".join(usage_md), encoding="utf8", newline="\n")

        gold_checked = all(x["gold_checked"] for x in report_rows)
        summary = {
            "out_dir": str(out_dir),
            "requests_path": str(db.requests_path),
            "mode": mode,
            "provider": usage_summary["provider"],
            "workers": effective_workers,
            "resume": resume,
            "output_csv_sha256": hashlib.sha256(final_csv.read_bytes()).hexdigest(),
            "total_cases": len(report_rows),
            "contract_pass": sum(1 for x in report_rows if x["contract_pass"]),
            "gold_checked": gold_checked,
            "bookings_pass": sum(1 for x in report_rows if x["allocation"]) if gold_checked else None,
            "labelled_metrics": sum(x["labelled_metrics"] for x in report_rows),
            "metric_misses": sum(len(x["metric_misses"]) for x in report_rows),
            "comparison_fields_pass": sum(1 for x in report_rows if x["comparison_fields"]) if gold_checked else None,
            "mismatches": [
                x
                for x in report_rows
                if gold_checked and not (x["allocation"] and x["comparison_fields"] and not x["metric_misses"])
            ],
            "usage": usage_summary,
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return summary
    finally:
        for w_db in worker_dbs:
            try:
                w_db.close()
            except Exception:
                pass
        db.close()
        if server is not None:
            server.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Clean-Room Unified Agentic Campaign Decision System (v7).")
    parser.add_argument(
        "--requests",
        type=Path,
        default=None,
        help="Path to requests CSV (default: <data_dir>/sample_marketing_requests.csv)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to dataset directory containing SQLite tables & media/",
    )
    parser.add_argument(
        "--vlm-dir",
        type=Path,
        default=None,
        help="Path to local VLM model cache directory (.model-cache/vlm)",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory path")
    parser.add_argument("--mode", choices=["agentic", "tools_only"], default="agentic")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--resume", action="store_true", help="Resume from existing progress.jsonl skipping completed cases")
    parser.add_argument("--timeout", type=float, default=90.0, help="Per-call model HTTP timeout in seconds")
    parser.add_argument("--llm-coverage", action="store_true", help="Also run guardrails check_coverage via LLM")
    parser.add_argument("--force-vlm-describe", action="store_true", help="Force VLM frame description on every case")
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="LLM/VLM provider (local, openai, openai-compatible, dashscope, aliyun, gemini, anthropic, deepseek, zhipu, moonshot, kimi, openrouter, siliconflow, vllm, ollama)",
    )
    parser.add_argument("--base-url", type=str, default=None, help="Custom OpenAI-compatible or REST API base URL")
    parser.add_argument("--model", type=str, default=None, help="Model identifier override")
    parser.add_argument("--api-key-env", type=str, default=None, help="Environment variable name holding the API key")
    parser.add_argument("--pi-models-json", type=Path, default=None, help="Optional Pi Agent models.json runtime config path")
    parser.add_argument("--pi-provider", type=str, default=None, help="Provider key inside Pi models.json")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent worker threads (cloud/tools_only modes; default 1)")
    args = parser.parse_args()
    run_batch(
        args.out,
        requests_path=args.requests,
        data_dir=args.data_dir,
        vlm_dir=args.vlm_dir,
        mode=args.mode,
        port=args.port,
        resume=args.resume,
        timeout_s=args.timeout,
        run_llm_coverage=args.llm_coverage,
        force_vlm_describe=args.force_vlm_describe,
        provider=args.provider,
        base_url=args.base_url,
        model=args.model,
        api_key_env=args.api_key_env,
        pi_models_json=args.pi_models_json,
        pi_provider=args.pi_provider,
        workers=args.workers,
    )
