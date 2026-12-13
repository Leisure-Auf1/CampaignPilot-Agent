"""Official 8-column validator and optional gold-reference development scorer."""
from collections import Counter
import csv
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re

from funding import cents
import source

FIELDS = (
    "case_id allocations_json unallocated_budget_usd decision_metrics_json "
    "creative_recommendations_json comparisons_json evidence_refs_json rationale"
).split()


def require(test, reason):
    if not test:
        raise ValueError(reason)


def _parse_decimal(val) -> Decimal | None:
    if val is None:
        return None
    if isinstance(val, Decimal):
        return val
    s = str(val).strip()
    if not s:
        return None
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def _approx_equal(a, b, tol: float = 1e-8) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) < tol


def _quote_contribution(q: dict, r: dict, cap: dict) -> Decimal | None:
    """Resolve per-outcome net contribution (outcome_value_usd - incentive_cost_usd) safely."""
    ic = _parse_decimal(q.get("incentive_cost_usd")) or Decimal("0")
    ov = _parse_decimal(q.get("outcome_value_usd"))
    if ov is not None:
        return ov - ic
    terms = cap.get("reason") or ""
    hit = re.search(r"contribution is \$([\d.]+) per", terms, re.I)
    if hit:
        val = _parse_decimal(hit.group(1))
        if val is not None:
            return val - ic
    ad_id = (r.get("ad") or {}).get("ad_id")
    question = q.get("question") or ""
    if ad_id and question:
        matches = re.findall(r"\$(\d+(?:\.\d+)?)([^$]{0,72}?)\b(ad_\d+)\b", question)
        found = next((price for price, _, key in matches if key == ad_id), None)
        val = _parse_decimal(found)
        if val is not None:
            return val - ic
    return None


def _latest_report(rows: list[dict]) -> dict:
    """Select the latest report by reported_on, breaking ties by last occurrence (matching evidence.snapshot)."""
    if not rows:
        return {}
    return max(enumerate(rows), key=lambda t: ((t[1].get("reported_on") or ""), t[0]))[1]


def compact(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def decode(r, strict=False):
    require(list(r) == FIELDS and (r.get("rationale") or "").strip(), "record")
    for name in FIELDS:
        if name.endswith("_json"):
            raw = r[name]
            x = json.loads(raw)
            require(type(x) == list and all(type(a) == dict for a in x), name)
            if strict:
                require(raw == compact(x) and "\n" not in raw and "\r" not in raw, "JSON encoding")
            r[name] = x
    return r


def pair(x):
    return x["scope"]["scope_id"], x["ad_variant_id"]


def booking(x):
    return sorted((pair(a), cents(a["allocation_usd"])) for a in x["allocations_json"]), cents(x["unallocated_budget_usd"])


def aligned(m, n):
    for f in ("primary", "secondary"):
        a, b = m[f], n[f]
        for key in ("name", "status", "unit", "operator", "limit", "meets_limit"):
            if a.get(key) != b.get(key):
                return False
        if a["value"] != b["value"] and (None in (a["value"], b["value"]) or abs(a["value"] - b["value"]) > 0.0050001):
            return False
    return all(k not in n or n[k] == m[k] for k in ("qualifying_outcomes", "spend_usd"))


def check(case, output):
    q = case["request"]
    day = q["as_of"]
    require(output["case_id"] == q["case_id"], "wrong case")
    items = {x["delivery_id"]: x for x in output["decision_metrics_json"]}
    refs = {x["source_id"] for x in output["evidence_refs_json"] if x["detail"]}
    require(len(items) == len(case["records"]) == len(output["decision_metrics_json"]), "metrics coverage")
    require({q["campaign_id"], q["case_id"]} <= refs, "brief and request")
    eligible = {}
    tests = {}
    for r in case["records"]:
        d, a, s = r["delivery"], r["ad"], r["scope"]
        k = d["delivery_id"]
        require(k in items, "missing delivery metric")
        m = items[k]
        require(
            s["case_id"] == q["case_id"]
            and d["scope_id"] == s["scope_id"]
            and d["ad_id"] == a["ad_id"]
            and d["delivery_date"] <= day
            and pair(m) == (d["scope_id"], d["ad_id"]),
            "join",
        )
        require({k, d["ad_id"], d["scope_id"]} <= refs and _approx_equal(m["spend_usd"], d["spend_usd"]), "delivery")
        for table, batch in r["history"].items():
            for x in batch:
                require(x["reported_on"] <= day and x["delivery_id"] == k, "future or foreign report")
                if table == "ab_tests":
                    tests.setdefault(x["comparison_id"], set()).add(x["arm_id"])
                if table == "video_segment_metrics":
                    seg = next((z for z in m.get("video", []) if z.get("report_id") == x["segment_report_id"]), None)
                    require(
                        seg is not None
                        and seg["report_id"] in refs
                        and seg["window_ms"] == [x["segment_start_ms"], x["segment_end_ms"]]
                        and seg["clicks"] == x["cta_clicks"]
                        and seg["start"] == x["playbacks_at_start"],
                        "video",
                    )
        for l in r["limits"]:
            require(
                max(l.get("effective_on") or "", l.get("reported_on") or "") <= day
                and (l["scope_id"], l["ad_id"]) == pair(m),
                "limit cutoff",
            )
        cap = max(
            r["limits"],
            key=lambda l: (l.get("effective_on") or "", l.get("reported_on") or ""),
            default={},
        )
        if cap:
            require(cap["limit_id"] in refs, "limit source")

        outcome_rows = [
            x
            for x in r["history"].get("outcome_reports", [])
            if x.get("stage") == "outcome" and x.get("event") == q["success_event"]
        ]
        if "signed seven-day reconciliation" in (q.get("question") or "").lower():
            outcome_rows = [
                x
                for x in outcome_rows
                if "signed seven-day" in (x.get("measurement_definition") or "").lower()
            ]
        y = _latest_report(outcome_rows)
        sec_rows = [
            x
            for x in r["history"].get("secondary_reports", [])
            if x.get("metric") == q["secondary_metric"]
        ]
        g = _latest_report(sec_rows)

        n, num, den = y.get("count"), g.get("numerator"), g.get("denominator")
        z = m["secondary"]
        require(
            all(
                not x or (x.get("report_id") in refs and x.get("report_id") == part.get("report_id"))
                for x, part in [(y, m["primary"]), (g, z)]
            ),
            "latest report",
        )
        require(n == m["qualifying_outcomes"] and num == z.get("numerator") and den == z.get("denominator"), "counts")
        sec_limit_dec = _parse_decimal(q.get("secondary_limit_pct"))
        sec_limit_float = float(sec_limit_dec) if sec_limit_dec is not None else None
        require(
            z["operator"] == q["secondary_operator"]
            and _approx_equal(z["limit"], sec_limit_float)
            and z["name"] == q["secondary_metric"]
            and m["primary"]["name"] == q["objective"],
            "objective",
        )
        passed = None
        if num is not None and den:
            if (g.get("settles_on") or "") > day:
                require(z["status"] == "partial_window" and z["value"] is None, "guard state")
            elif sec_limit_dec is not None:
                limit = sec_limit_dec * Decimal(str(den))
                passed = (
                    Decimal(100) * Decimal(str(num)) <= limit
                    if q["secondary_operator"] == "<="
                    else Decimal(100) * Decimal(str(num)) >= limit
                )
                expected_rate = float(Decimal(100) * Decimal(str(num)) / Decimal(str(den)))
                require(z["status"] == "confirmed" and _approx_equal(z["value"], expected_rate), "rate")
            else:
                require(z["status"] == "unavailable" and z["value"] is None, "guard state")
        else:
            require(z["status"] == ("pending" if g and num is None else "unavailable") and z["value"] is None, "guard state")
        if not ("worst_case_pct" in z and z["status"] == "pending"):
            require(z["meets_limit"] is passed, "guard")
        if n is not None:
            if (y.get("settles_on") or "") > day:
                require(m["primary"]["status"] == "partial_window" and m["primary"]["value"] is None, "partial primary")
            else:
                obj = q["objective"]
                spend_dec = _parse_decimal(d.get("spend_usd"))
                if obj == "cost_per_outcome":
                    if n and spend_dec is not None:
                        expected_val = float(spend_dec / Decimal(str(n)))
                        require(_approx_equal(m["primary"]["value"], expected_val), "objective calculation")
                    else:
                        require(m["primary"]["value"] is None, "objective calculation")
                elif obj == "net_value":
                    contrib = _quote_contribution(q, r, cap)
                    if contrib is None or spend_dec is None:
                        require(
                            m["primary"]["status"] == "unavailable" and m["primary"]["value"] is None,
                            "objective calculation",
                        )
                    else:
                        expected_val = float(contrib * Decimal(str(n)) - spend_dec)
                        require(_approx_equal(m["primary"]["value"], expected_val), "objective calculation")
                else:
                    require(_approx_equal(m["primary"]["value"], float(n)), "objective calculation")
        else:
            require(m["primary"]["value"] is None, "unknown primary")
        if passed and n and s["eligible"] and a["campaign_id"] == q["campaign_id"] and a["ad_source"] == "campaign":
            eligible[pair(m)] = (s, cap, n, d)

    used = Counter()
    seen = set()
    for k, amount in booking(output)[0]:
        require(k in eligible and amount > 0 and k not in seen, "unqualified, duplicate or empty")
        seen.add(k)
        s, l, n, d = eligible[k]
        used[k[0]] += amount
        require(s.get("max_spend_usd") in (None, "") or used[k[0]] <= cents(s["max_spend_usd"]), "scope cap")
        require(l.get("max_spend_usd") in (None, "") or amount <= cents(l["max_spend_usd"]), "ad cap")
        require(
            l.get("remaining_capacity") in (None, "")
            or amount * n <= l["remaining_capacity"] * cents(d["spend_usd"]),
            "capacity",
        )

    leftover = cents(output["unallocated_budget_usd"])
    require(leftover + sum(used.values()) == cents(q["budget_usd"]), "accounting")

    analyzed = {}
    for t in output["comparisons_json"]:
        require(
            all(isinstance(t.get(k), list) and t.get(k) and all(isinstance(v, str) for v in t[k]) for k in ("arms", "varied", "held_fixed")),
            "test shape",
        )
        if t.get("status") == "analyzed":
            require(t.get("comparison_id") in refs and t.get("finding"), "comparison ref")
            analyzed[t["comparison_id"]] = set(t["arms"])
        else:
            require(t.get("status") == "proposed" and t.get("comparison_id") is None and t.get("decision_rule"), "test design")
            if "estimated_cost_usd" in t and "price_per_arm_usd" in t:
                require(
                    cents(t["available_for_test_usd"]) == leftover
                    and cents(t["estimated_cost_usd"]) == 2 * cents(t["price_per_arm_usd"]) + cents(t["setup_usd"]),
                    "test price",
                )
    require(analyzed == {k: v for k, v in tests.items() if len(v) > 1}, "arms")


def score(folder: Path, db: source.Sample, requests_batch: list[dict] | None = None):
    """Validate output.csv against SQLite contracts and (when gold covers all cases) sample_output.csv."""
    csv.field_size_limit(2**23)
    data_dir = db.data_dir
    template_path = data_dir / "output.csv"
    if template_path.is_file():
        with template_path.open(encoding="utf-8-sig") as f:
            require(next(csv.reader(f)) == FIELDS, "template")
    q = requests_batch if requests_batch is not None else db.batch
    path = folder / "output.csv"
    require(b"\r" not in path.read_bytes(), "line endings")
    with path.open(encoding="utf8", newline="") as f:
        records = [decode(r, True) for r in csv.DictReader(f)]
    require([x["case_id"] for x in records] == [x["case_id"] for x in q], "ID order")

    gold_path = data_dir / "sample_output.csv"
    gold = {}
    if gold_path.is_file():
        gold = {r["case_id"]: decode(r) for r in source.load_csv_rows(gold_path)}
    has_full_gold = bool(gold) and all(x["case_id"] in gold for x in q)

    report_rows = []
    for request, r in zip(q, records, strict=True):
        case = db.retrieve(request)
        contract_pass = True
        contract_error = None
        try:
            check(case, r)
        except Exception as exc:
            contract_pass = False
            contract_error = str(exc)
        if has_full_gold:
            g = gold[r["case_id"]]
            bypair = {pair(m): m for m in r["decision_metrics_json"]}
            ms = g["decision_metrics_json"]
            misses = [pair(m) for m in ms if pair(m) not in bypair or not aligned(bypair[pair(m)], m)]

            def designs(x):
                return sorted(
                    (t["status"], str(t["comparison_id"]), t.get("fits_budget"), t.get("available_for_test_usd"), t.get("estimated_cost_usd"))
                    for t in x["comparisons_json"]
                )

            report_rows.append(
                dict(
                    case_id=r["case_id"],
                    checked_records=len(case["records"]),
                    contract_pass=contract_pass,
                    contract_error=contract_error,
                    gold_checked=True,
                    allocation=booking(g) == booking(r),
                    labelled_metrics=len(ms),
                    metric_misses=misses,
                    comparison_fields=designs(g) == designs(r),
                )
            )
        else:
            report_rows.append(
                dict(
                    case_id=r["case_id"],
                    checked_records=len(case["records"]),
                    contract_pass=contract_pass,
                    contract_error=contract_error,
                    gold_checked=False,
                    allocation=None,
                    labelled_metrics=len(r["decision_metrics_json"]),
                    metric_misses=[],
                    comparison_fields=None,
                )
            )
    return report_rows
