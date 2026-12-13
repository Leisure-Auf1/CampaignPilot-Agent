"""Standalone final-gate submission checker for output.csv.

Verifies every hard gate required before official submission:
1. Exact 8-column header matching the published output contract.
2. Exact row count & row-by-row case_id ordering matching input requests CSV.
3. Valid UTF-8 encoding with zero CR ('\\r') bytes (LF line endings only).
4. All 5 '*_json' columns are valid compact JSON arrays of dicts (no embedded newlines).
5. Non-empty 'rationale' on every row.
6. Exact integer-cent budget conservation on every row:
   sum(allocations_json[*].allocation_usd) + unallocated_budget_usd == request.budget_usd,
   strictly positive allocations, and no duplicate (scope_id, ad_variant_id) per row.
7. Summarizes real LLM/VLM call coverage, token counts, and fallback/error counts
   when telemetry.json or progress.jsonl is available.
"""
import argparse
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

FIELDS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]
JSON_FIELDS = [f for f in FIELDS if f.endswith("_json")]


def _cents(val: Any) -> int:
    try:
        d = Decimal(str(val)) * 100
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"invalid currency value: {val!r}") from exc
    if d < 0 or d != int(d):
        raise ValueError(f"negative or sub-cent currency value: {val!r}")
    return int(d)


def _compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def check_submission(
    requests_csv: Path,
    output_csv: Path,
    *,
    telemetry_json: Path | None = None,
    progress_jsonl: Path | None = None,
) -> dict[str, Any]:
    csv.field_size_limit(2**23)
    errors: list[str] = []

    req_path = requests_csv.resolve(strict=True)
    out_path = output_csv.resolve(strict=True)
    raw_bytes = out_path.read_bytes()
    out_sha = hashlib.sha256(raw_bytes).hexdigest()

    # Gate 1: UTF-8 & zero CR
    cr_free = b"\r" not in raw_bytes
    if not cr_free:
        errors.append("output.csv contains CR (\\r) bytes; must use LF line endings")
    try:
        text = raw_bytes.decode("utf-8")
        utf8_ok = True
    except UnicodeDecodeError as exc:
        utf8_ok = False
        errors.append(f"output.csv is not valid UTF-8: {exc}")
        text = ""

    with req_path.open("r", encoding="utf-8-sig", newline="") as f:
        req_rows = list(csv.DictReader(f))
    req_ids = [r["case_id"] for r in req_rows]
    req_by_id = {r["case_id"]: r for r in req_rows}

    out_rows: list[dict[str, str]] = []
    header_ok = False
    if utf8_ok:
        reader = csv.reader(text.splitlines())
        header = next(reader, None)
        header_ok = header == FIELDS
        if not header_ok:
            errors.append(f"header mismatch: expected {FIELDS}, got {header}")
        else:
            for row_idx, vals in enumerate(reader, 2):
                if len(vals) != len(FIELDS):
                    errors.append(f"line {row_idx}: expected {len(FIELDS)} columns, got {len(vals)}")
                    continue
                out_rows.append(dict(zip(FIELDS, vals)))

    out_ids = [r["case_id"] for r in out_rows]
    row_count_ok = len(out_rows) == len(req_rows)
    id_order_ok = out_ids == req_ids
    if not row_count_ok:
        errors.append(f"row count mismatch: expected {len(req_rows)}, got {len(out_rows)}")
    if not id_order_ok:
        missing = [cid for cid in req_ids if cid not in set(out_ids)]
        extra = [cid for cid in out_ids if cid not in set(req_ids)]
        errors.append(f"case_id order/coverage mismatch (missing={len(missing)}, extra={len(extra)})")

    json_ok_rows = 0
    rationale_ok_rows = 0
    budget_ok_rows = 0
    total_allocations = 0
    total_allocated_cents = 0
    total_unallocated_cents = 0

    for row in out_rows:
        cid = row["case_id"]
        row_json_ok = True
        parsed: dict[str, Any] = {}
        for jf in JSON_FIELDS:
            raw = row[jf]
            try:
                val = json.loads(raw)
                if not isinstance(val, list) or not all(isinstance(item, dict) for item in val):
                    errors.append(f"{cid}: {jf} must be a JSON array of objects")
                    row_json_ok = False
                elif raw != _compact(val) or "\n" in raw or "\r" in raw:
                    errors.append(f"{cid}: {jf} is not compact single-line JSON")
                    row_json_ok = False
                parsed[jf] = val
            except Exception as exc:
                errors.append(f"{cid}: invalid JSON in {jf}: {exc}")
                row_json_ok = False
        if row_json_ok:
            json_ok_rows += 1

        if row["rationale"].strip():
            rationale_ok_rows += 1
        else:
            errors.append(f"{cid}: rationale is empty")

        if row_json_ok and cid in req_by_id:
            try:
                budget_c = _cents(req_by_id[cid]["budget_usd"])
                unalloc_c = _cents(row["unallocated_budget_usd"])
                alloc_sum_c = 0
                seen_pairs = set()
                for a in parsed["allocations_json"]:
                    amt_c = _cents(a["allocation_usd"])
                    if amt_c <= 0:
                        errors.append(f"{cid}: non-positive allocation {a}")
                    pair_key = (a["scope"]["scope_id"], a["ad_variant_id"])
                    if pair_key in seen_pairs:
                        errors.append(f"{cid}: duplicate placement allocation {pair_key}")
                    seen_pairs.add(pair_key)
                    alloc_sum_c += amt_c
                    total_allocations += 1
                if alloc_sum_c + unalloc_c != budget_c:
                    errors.append(
                        f"{cid}: budget conservation failed: alloc={alloc_sum_c} + unalloc={unalloc_c} != budget={budget_c}"
                    )
                else:
                    budget_ok_rows += 1
                total_allocated_cents += alloc_sum_c
                total_unallocated_cents += unalloc_c
            except Exception as exc:
                errors.append(f"{cid}: budget check exception: {exc}")

    # Optional telemetry & progress coverage audit
    tel_path = telemetry_json or (out_path.parent / "evaluation" / "telemetry.json")
    prog_path = progress_jsonl or (out_path.parent / "progress.jsonl")
    telemetry_summary: dict[str, Any] | None = None
    if tel_path.is_file():
        tel_data = json.loads(tel_path.read_text(encoding="utf-8"))
        s = tel_data.get("summary") or {}
        per_case = tel_data.get("per_case") or []
        total_cases = max(1, len(req_rows))
        llm_cases = int(s.get("cases_with_llm", sum(1 for x in per_case if x.get("agentic_llm_used"))))
        telemetry_summary = {
            "source": str(tel_path),
            "mode": s.get("mode"),
            "model": s.get("model"),
            "cases_with_llm": llm_cases,
            "llm_coverage_pct": round(100.0 * llm_cases / total_cases, 2),
            "cases_with_vlm_images": int(s.get("cases_with_vlm_images", 0)),
            "total_calls": int(s.get("total_calls", 0)),
            "ok_calls": int(s.get("ok_calls", 0)),
            "error_calls": int(s.get("error_calls", 0)),
            "total_images": int(s.get("total_images", 0)),
            "total_tokens": int(s.get("total_tokens", 0)),
            "fallback_cases": int(s.get("fallback_cases", 0)),
        }
    elif prog_path.is_file():
        by_cid = {}
        for line in prog_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                by_cid[rec["case_id"]] = rec
            except Exception:
                continue
        llm_cases = sum(1 for cid in req_ids if (by_cid.get(cid, {}).get("telemetry") or {}).get("agentic_llm_used"))
        fb_cases = sum(1 for cid in req_ids if by_cid.get(cid, {}).get("status") != "ok")
        telemetry_summary = {
            "source": str(prog_path),
            "cases_with_llm": llm_cases,
            "llm_coverage_pct": round(100.0 * llm_cases / max(1, len(req_ids)), 2),
            "fallback_cases": fb_cases,
        }

    report = {
        "passed": len(errors) == 0,
        "requests_csv": str(req_path),
        "output_csv": str(out_path),
        "output_csv_sha256": out_sha,
        "expected_rows": len(req_rows),
        "actual_rows": len(out_rows),
        "gates": {
            "utf8_valid": utf8_ok,
            "lf_only_no_cr": cr_free,
            "header_exact_8_cols": header_ok,
            "row_count_match": row_count_ok,
            "case_id_order_match": id_order_ok,
            "json_valid_rows": f"{json_ok_rows}/{len(req_rows)}",
            "rationale_nonempty_rows": f"{rationale_ok_rows}/{len(req_rows)}",
            "budget_conserved_rows": f"{budget_ok_rows}/{len(req_rows)}",
        },
        "totals": {
            "total_funded_placements": total_allocations,
            "total_allocated_usd": round(total_allocated_cents / 100.0, 2),
            "total_unallocated_usd": round(total_unallocated_cents / 100.0, 2),
        },
        "telemetry": telemetry_summary,
        "error_count": len(errors),
        "errors": errors[:50],
    }
    return report


def main():
    parser = argparse.ArgumentParser(description="Final hard-gate checker for output.csv submissions.")
    parser.add_argument("--requests", type=Path, required=True, help="Input requests CSV path")
    parser.add_argument("--output", type=Path, required=True, help="Generated output.csv path")
    parser.add_argument("--telemetry", type=Path, default=None, help="Optional telemetry.json path")
    parser.add_argument("--progress", type=Path, default=None, help="Optional progress.jsonl path")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON report")
    args = parser.parse_args()

    rep = check_submission(
        args.requests,
        args.output,
        telemetry_json=args.telemetry,
        progress_jsonl=args.progress,
    )
    text = json.dumps(rep, indent=2, ensure_ascii=False)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    if not rep["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
