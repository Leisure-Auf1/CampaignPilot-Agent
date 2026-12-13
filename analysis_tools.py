"""Contract term extraction, A/B comparison analysis, and test feasibility calculator."""
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal
from math import ceil
import re

from metrics import measure


def find(pattern, text, default=""):
    hit = re.search(pattern, text, re.I)
    return hit.group(1) if hit else default


def latest(r):
    return max(r["limits"], key=lambda x: (x["effective_on"], x["reported_on"]), default={})


def quote(q, r):
    terms = latest(r).get("reason") or ""
    ad = r["ad"]["ad_id"]
    raw_ov = str(q.get("outcome_value_usd") or "").strip()
    if raw_ov:
        value = raw_ov
    else:
        value = find(r"contribution is \$([\d.]+) per", terms)
        if not value:
            matches = re.findall(r"\$(\d+(?:\.\d+)?)([^$]{0,72}?)\b(ad_\d+)\b", q["question"])
            value = next((price for price, _, key in matches if key == ad), None)
    if value is not None and str(value).strip():
        raw_ic = str(q.get("incentive_cost_usd") or "").strip() or "0"
        return Decimal(str(value).strip()) - Decimal(raw_ic)
    return None


def capacity(q, r):
    d = r["delivery"]
    cap = latest(r)
    amounts = [float(q["budget_usd"]), r["scope"]["max_spend_usd"], cap.get("max_spend_usd")]
    slots = cap.get("remaining_capacity")
    count = (r["outcome"] or {}).get("count")
    if slots is not None:
        amounts.append(int(100 * slots * d["spend_usd"] / count) / 100 if count else 0)
    return min(x for x in amounts if x is not None)


def candidate(q, r):
    margin = quote(q, r) if q["objective"] == "net_value" else None
    m = measure(q, r, margin)
    cost = r["delivery"]["spend_usd"]
    n = m["qualifying_outcomes"]
    limit = capacity(q, r)
    minimum = int(find(r"at least (\d+) confirmed", q["question"], "1"))
    issues = []
    if not r["eligible"]:
        issues.append("outside eligible client scope")
    if m["primary"]["status"] != "confirmed" or not n or n < minimum or cost <= 0:
        issues.append("insufficient settled outcomes or missing terms")
    guard = m["secondary"]
    fixed = re.search(r"records (\d+) misroutes among the (\d+) adjudicated", q["question"])
    if fixed and guard["status"] == "pending" and "worst-case" in q["question"]:
        observed, done = map(int, fixed.groups())
        total = r["secondary"]["denominator"]
        if 0 <= observed <= done <= total and "denominator stays" in q["question"]:
            worst = (observed + total - done) * 100 / total
            guard.update(
                best_case_pct=observed * 100 / total,
                worst_case_pct=worst,
                additional_tolerated=int(guard["limit"] * total / 100) - observed,
                meets_limit=worst <= guard["limit"],
            )
    if "require zero live-mode" in q["question"].lower():
        safety = [x for x in r["history"]["secondary_reports"] if x["metric"] == "live_mode_misrouting_rate"]
        if not safety or safety[-1]["numerator"] != 0 or (safety[-1]["settles_on"] or "") > q["as_of"]:
            issues.append("zero-misroute requirement not established")
        if safety:
            m["additional_audit"] = safety[-1]
    if guard["meets_limit"] is not True:
        issues.append("secondary " + ("fails" if m["secondary"]["meets_limit"] is False else m["secondary"]["status"]))
    if limit <= 0:
        issues.append("no remaining clearance")
    block = "indivisible" in latest(r).get("reason", "").lower() or "no partial" in q["question"].lower()
    if block and limit != latest(r).get("max_spend_usd"):
        issues.append("incomplete block")
    yield_rate = (n or 0) / cost if cost else 0
    score = yield_rate
    if (block or margin is not None) and r["outcome_status"] == "confirmed" and cost > 0:
        projected = int(Decimal(str(limit)) * (n or 0) / Decimal(str(cost))) if cost else 0
        m["forecast"] = {"budget_usd": limit, "whole_outcomes": projected, "status": "projected"}
        if block:
            score = projected
        if margin is not None:
            gain = margin * projected - Decimal(str(limit))
            m["forecast"].update(net_value_usd=float(gain), contribution_usd=float(margin))
            score = float(gain) if "reservation" in q["question"].lower() else yield_rate * float(margin) - 1
            if gain <= 0:
                issues.append("nonpositive projected net value")
    m["delivery_id"] = r["delivery"]["delivery_id"]
    return dict(row=r, metric=m, score=score, limit=limit, issues=issues, block=block)


def readable(m):
    p, s = m["primary"], m["secondary"]
    value = round(p["value"], 4) if p["value"] is not None else p["status"]
    rate = str(round(s["value"], 4)) + "%" if s["value"] is not None else s["status"]
    return (
        f"{m['ad_variant_id']} {m['delivery_id']}: USD {m['spend_usd']} / "
        f"{m['qualifying_outcomes'] if m['qualifying_outcomes'] is not None else 'pending'} outcomes, "
        f"{p['name']} {value}, {s['name']} {rate} (pass={s['meets_limit']})"
    )


def comparisons(q, options):
    groups = defaultdict(lambda: defaultdict(list))
    for o in options:
        for a in o["row"]["history"]["ab_tests"]:
            groups[a["comparison_id"]][a["arm_id"]].append((o, a))
    results = []
    for cid, arms in groups.items():
        if len(arms) < 2:
            continue
        details, observations = [], []
        entries = [x for arm in arms.values() for x in arm]
        design = " ".join(a["assignment_method"] for _, a in entries)
        unsafe = bool(
            re.search(
                r"repeat shoppers|cannot clear|unlinked|expansion|overlap|never used|still open|cannot be joined",
                design,
                re.I,
            )
        )
        for arm, pairs in arms.items():
            ms = [o["metric"] for o, _ in pairs]
            details.append(arm + " " + "; ".join(map(readable, ms)))
            if len(ms) > 1:
                settled = all(m["primary"]["status"] == m["secondary"]["status"] == "confirmed" for m in ms)
                if unsafe or not settled or not re.search("disjoint|deduplication|one eligible assignment|assigned treatment has multiple", design, re.I):
                    details.append("Do not pool: independence or settlement not established. " + pairs[0][1]["assignment_method"])
                    for o, _ in pairs:
                        o["issues"].append("unresolved pooled cohort")
                else:
                    spend = sum(m["spend_usd"] for m in ms)
                    n = sum(m["qualifying_outcomes"] for m in ms)
                    num, den = [sum(o["row"]["secondary"][k] for o, _ in pairs) for k in ("numerator", "denominator")]
                    rate = num * 100 / den
                    ok = rate <= float(q["secondary_limit_pct"]) if q["secondary_operator"] == "<=" else rate >= float(q["secondary_limit_pct"])
                    details.append(
                        f"{arm} pooled USD {spend:.2f}/{n} = {round(spend/n,4) if n else 'undefined'} per outcome; "
                        f"{num}/{den} = {rate:.3f}%, pass={ok}"
                    )
                    for o, _ in pairs:
                        o["score"] = n / spend
                        o["metric"]["pooled_evidence"] = dict(
                            deliveries=[m["delivery_id"] for m in ms],
                            spend_usd=round(spend, 2),
                            outcomes=n,
                        )
                        if ok and "secondary fails" in o["issues"]:
                            o["issues"].remove("secondary fails")
                        o["metric"]["pooled_secondary"] = dict(numerator=num, denominator=den, meets_limit=ok)
                        if not ok:
                            o["issues"].append("pooled limit fails")
            observations.append({"arm_id": arm, "deliveries": [m["delivery_id"] for m in ms]})
        varied = []
        for k in ("ad_copy", "cta", "media_path"):
            if len({o["row"]["ad"][k] for o, _ in entries}) > 1:
                varied.append(k)
        if len({tuple((v["segment_start_ms"], v["segment_end_ms"]) for v in o["row"]["history"]["video_segment_metrics"]) for o, _ in entries}) > 1:
            varied.append("playback window")
        a = entries[-1][1]
        details.append(
            "Compare bundles only; do not attribute lift to one edit."
            if unsafe or len(varied) != 1
            else "Limit inference to this treatment and tested audience."
        )
        if "playback window" in varied:
            for o, _ in entries:
                seg = o["row"]["history"]["video_segment_metrics"]
                if seg:
                    details.append(
                        f"{o['metric']['delivery_id']} served {min(v['segment_start_ms'] for v in seg)}"
                        f"–{max(v['segment_end_ms'] for v in seg)} ms of the source."
                    )
        results.append(
            dict(
                status="analyzed",
                comparison_id=cid,
                arms=list(arms),
                varied=varied + [a["changed_element"]],
                held_fixed=[a["held_fixed"]],
                finding=" ".join(details),
                arm_evidence=observations,
            )
        )
    return results


def feasibility(q, options, balance):
    text = q["question"] + " " + " ".join(latest(o["row"]).get("reason", "") for o in options)
    price = find(r"\$(\d+(?:\.\d+)?)(?: of media)?[ -](?:for each|per)[ -]arm", text)
    fee = find(r"(?:(?:setup|one-time)(?: fee)?(?: of| is)?\s*\$(\d+(?:\.\d+)?)|plus\s+\$(\d+(?:\.\d+)?)\s*setup|one-time\s+\$(\d+(?:\.\d+)?))", text, "0")
    if not fee or fee == "0":
        m_fee = re.search(
            r"(?:setup|one-time)(?: fee)?(?: of| is)?\s*\$(\d+(?:\.\d+)?)|plus\s+\$(\d+(?:\.\d+)?)(?:\s*setup|\s*one-time)?",
            text,
            re.I,
        )
        fee = next((g for g in m_fee.groups() if g), "0") if m_fee else "0"
    cost = round(2 * float(price or 0) + float(fee), 2)
    result = dict(
        estimated_cost_usd=cost,
        available_for_test_usd=balance,
        fits_budget=balance >= cost,
        setup_usd=float(fee),
        price_per_arm_usd=float(price or 0),
        surplus_usd=round(balance - cost, 2),
    )
    month = r"(January|February|March|April|May|June|July|August|September|October|November|December) (\d+)"

    def parse(s):
        iso = find(r"(\d{4}-\d\d-\d\d)", s)
        if iso:
            return date.fromisoformat(iso)
        match = re.search(month, s)
        if match:
            names = month.split(")")[0][1:].split("|")
            return date(int(q["as_of"][:4]), names.index(match[1]) + 1, int(match[2]))
        return None

    start = parse(text[len(q["question"]):])
    end = parse(q["question"])
    if not price:
        quotes = re.findall(r"(\w+) costs \$(\d+) total, ([^.]+)", text)
        waits = find(r"allow (\w+) (?:more )?days after delivery", text)
        days = int(waits) if waits.isdigit() else {"one": 1, "two": 2, "three": 3}.get(waits)
        if not quotes or not start or not end or not days:
            return {}
        slots = []
        for name, amount, terms in quotes:
            minimum = int(find(r"needs (\d+)", terms, "0"))
            available = int(find(r"has (\d+)", terms, "0"))
            daily = int(find(r"(\d+) per arm per day", terms, "0"))
            if not (minimum and daily):
                continue
            ready = start + timedelta(days=days + ceil(minimum / daily))
            slots.append(
                dict(
                    name=name,
                    sample_per_arm=minimum,
                    available_per_arm=available,
                    result_date=ready.isoformat(),
                    fits_deadline=ready <= end,
                    enough_people=available >= minimum,
                    estimated_cost_usd=int(amount),
                    fits_budget=int(amount) <= balance,
                )
            )
        good = [x for x in slots if x["fits_deadline"] and x["fits_budget"] and x["enough_people"]]
        selected = max(good, key=lambda x: x["sample_per_arm"], default=None)
        return dict(
            inventory=slots,
            selected_slot=selected["name"] if selected else None,
            available_for_test_usd=balance,
            condition=(
                "Book only the largest feasible slot."
                if selected
                else "Defer until the roster covers both samples or reporting can finish earlier."
            ),
        )
    needed = find(r"(?:book|takes) (\d+) (?:distinct|unique)", text)
    daily = find(r"(\d+) (?:assigned )?per arm (?:each|per) day", text)
    available = find(r"(\d+) available per arm", text)
    wait = find(r"allow (\w+) days?", text).lower()
    if needed and daily and available:
        result.update(sample_per_arm=int(needed), enough_people=int(needed) <= int(available))
        days = int(wait) if wait.isdigit() else {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "seven": 7}.get(wait)
        if start and end and days is not None:
            ready = start + timedelta(days=ceil(int(needed) / int(daily)) + days)
            result.update(result_date=ready.isoformat(), fits_deadline=ready <= end)
    return result
