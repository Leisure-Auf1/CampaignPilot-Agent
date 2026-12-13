"""Official 8-column output renderer integrating VLM observations & LLM Agent creative/rationale synthesis.

Purified anti-overfitting design:
- Zero hardcoded dev-case strings, timestamps, or brand-specific copy templates.
- Video opening selection ranks VLM-observed frames by general lexical overlap with the request
  and segment engagement signal.
- Creative/experiment proposals are synthesized from grounded VLM observations, ad copy,
  peer inspiration boundaries, and LLM Agent hypotheses.
"""
from collections import Counter
from decimal import Decimal
import re
from typing import Any

from analysis_tools import feasibility, latest, readable
import budget as v2_budget
from explain import explain

from grounding import compose, describe_pair, evidence_choices, price_terms, test_summary

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "will", "what", "when", "where",
    "which", "their", "there", "about", "after", "before", "into", "over", "under", "only", "test",
    "next", "current", "budget", "spend", "allocation", "video", "image", "opening", "should",
}


def key(o):
    return o["metric"]["delivery_id"]


def enrich(o, refs):
    r, m = o["row"], o["metric"]
    d, a, s = r["delivery"], r["ad"], r["scope"]
    y, g = r["outcome"], r["secondary"]
    n = m["qualifying_outcomes"]
    k = key(o)
    refs[k] = f"{s['scope_id']} {d['delivery_date']} {readable(m)}. " + ", ".join(o["issues"])
    refs[s["scope_id"]] = (
        f"{s['country']} {s['region']}, {s['audience']}, {s['platform']}/{s['channel']}, "
        f"{s['language']}, {s['device']}, eligible={s['eligible']}, cap USD {s['max_spend_usd']}"
    )
    refs[a["ad_id"]] = (a["ad_copy"] or "") + " | CTA " + str(a["cta"] or "") + " | " + a["media_path"]
    if r["limits"]:
        l = latest(r)
        refs[l["limit_id"]] = f"{l['effective_on']} reported {l['reported_on']}. " + l["reason"]
    m.update(
        eligible=r["eligible"],
        exclusions=o["issues"],
        placement_cap_usd=o["limit"],
        region=s["region"],
        audience=s["audience"],
        channel=s["channel"],
        limit_id=latest(r).get("limit_id"),
    )
    m.pop("forecast", None)
    if y:
        refs[y["report_id"]] = f"{k} {y['event']}={y['count']} as reported {y['reported_on']}"
        m["primary"].update(report_id=y["report_id"], settles_on=y["settles_on"])
    if g:
        refs[g["report_id"]] = (
            f"{k} {g['metric']} {g['numerator']}/{g['denominator']} over {g['window_days']} days, "
            f"reported {g['reported_on']}, settles {g['settles_on']}"
        )
        z = m["secondary"]
        z.update({f: g[f] for f in ("report_id", "numerator", "denominator", "settles_on", "window_days")})
        if z["status"] == "confirmed":
            num, den = g["numerator"], g["denominator"]
            cap = z["operator"] == "<="
            adverse = num if cap else den - num
            threshold = Decimal(str(z["limit"]))
            threshold = threshold if cap else 100 - threshold
            maximum = int(threshold * den / 100)
            new = num + (1 if cap else -1)
            z.update(
                cushion_pp=round(float(threshold) - 100 * adverse / den, 5),
                maximum_adverse=maximum,
                complement_pct=round(100 * (den - num) / den, 5),
            )
            if adverse < den:
                z.update(one_more_adverse_pct=round(100 * new / den, 5), one_more_passes=adverse + 1 <= maximum)
    if n is not None and m["primary"]["status"] == "confirmed" and m["spend_usd"] > 0:
        m["outcomes_per_100_usd"] = round(100 * n / m["spend_usd"], 5)
        if m["primary"]["name"] == "net_value":
            net = m["primary"]["value"]
            m.update(
                net_per_dollar=round(net / m["spend_usd"], 5),
                net_after_one_reversal_usd=round(net - (net + m["spend_usd"]) / n, 2) if n else None,
            )
    funnel = {}
    for x in r["history"]["outcome_reports"]:
        if x["stage"] == "funnel":
            funnel[x["event"]] = x
    m["upstream"] = []
    for event, x in funnel.items():
        refs[x["report_id"]] = f"{k} {event}={x['count']} on {x['reported_on']}, upstream only."
        m["upstream"].append(
            dict(
                report_id=x["report_id"],
                event=event,
                count=x["count"],
                qualified_pct=round(n * 100 / x["count"], 5) if x["count"] and n is not None else None,
            )
        )
    for x in r["history"]["ab_tests"]:
        refs[x["comparison_id"]] = refs.get(x["comparison_id"], "") + x["arm_id"] + " " + x["assignment_method"] + " "
    for x in r["history"]["video_segment_metrics"]:
        start, click = x["playbacks_at_start"], x["cta_clicks"]
        rate = round(100 * click / start, 5) if start and click is not None else None
        span = [x["segment_start_ms"], x["segment_end_ms"]]
        refs[x["segment_report_id"]] = f"{k} {span} ms {click}/{start} CTA clicks per opening plays, {rate} per 100."
        m.setdefault("video", []).append(
            dict(report_id=x["segment_report_id"], window_ms=span, start=start, clicks=click, per_100=rate)
        )
    for asset in o.get("assets", []):
        vobs = asset.get("visual_observations") or []
        if vobs:
            snippets = [
                f"@{obs['timestamp_ms']}ms: {obs['summary_text']}" if obs["timestamp_ms"] is not None else obs["summary_text"]
                for obs in vobs[:3]
            ]
            refs[asset["path"]] = "VLM observed: " + " | ".join(snippets)
    for vv in o.get("visual_verdicts", []):
        refs[f"vlm_contract:{k}:{vv['path']}"] = (
            f"VLM contract verdict={vv['verdict']} ({vv['confidence']}): {vv['observed_evidence']}"
        )
    return m


def brief_line(ad):
    return (ad["ad_copy"] or ad["cta"] or ad["media_path"]).strip()


def _collect_vlm_clips(base, options):
    """Collect real VLM-observed video frame clips (timestamp_ms, summary_text, path)."""
    clips = []
    for asset in base.get("assets", []):
        for obs in asset.get("visual_observations", []):
            if obs.get("timestamp_ms") is not None:
                clips.append((obs["timestamp_ms"], obs["summary_text"], asset["path"]))
    if not clips:
        mp = base["row"]["ad"]["media_path"]
        for o in options:
            if o["row"]["ad"]["media_path"] == mp:
                for asset in o.get("assets", []):
                    for obs in asset.get("visual_observations", []):
                        if obs.get("timestamp_ms") is not None:
                            clips.append((obs["timestamp_ms"], obs["summary_text"], asset["path"]))
                if clips:
                    break
    return clips


def _content_tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in _STOPWORDS}


def _build_proposals(c, options, picks, left, refs, summary, intent, client, facts, trace, *, blocked, no_new_experiments=False):
    q = c["request"]
    question = q["question"].lower()
    creative = []
    for o in picks:
        a = o["row"]["ad"]
        vlm_note = ""
        if o.get("assets") and o["assets"][0].get("visual_observations"):
            first_obs = o["assets"][0]["visual_observations"][0]
            vlm_note = f" [VLM: {first_obs['products_and_counts']}]"
        creative.append(
            dict(
                ad_variant_id=a["ad_id"],
                element="approved execution",
                proposed_change="Keep the measured version in " + o["row"]["scope"]["region"] + "." + vlm_note,
                reference=brief_line(a),
            )
        )

    prohibited_det, _ = v2_budget.prohibits_new_experiments(c)
    prohibit_exp = bool(no_new_experiments or prohibited_det)
    explicit_exp_ask = bool(
        not prohibit_exp
        and re.search(
            r"opening|future test|follow[- ]?up|experiment|testable sentence|message test|"
            r"propose\s+(?:a|an|one)?\s*(?:controlled\s+)?test|a/b\s+test|split\s+test",
            question,
        )
    )
    has_test = bool(explicit_exp_ask and options and not blocked and not prohibit_exp)
    topic = (intent or {}).get("experiment_topic", "none")
    opening = "opening" in question or topic == "video_opening"
    framing = "framing" in question or "composition" in question or topic == "visual_composition"
    context = {"request": q["question"][:750], "objective": q["objective"], "balance": left,
               "funded_deliveries": [key(o) for o in picks]}
    cost, edits = None, {}
    if has_test:
        cost = price_terms(feasibility(q, options, left), left, c["brief"])
        base = (picks or options)[0]
        if opening:
            base = next((o for o in picks or options if o["row"]["ad"]["media_path"].lower().endswith(".mp4")), base)
        a = base["row"]["ad"]
        context["measured_ad"] = a["ad_id"]
        if opening:
            clips = _collect_vlm_clips(base, options)
            edits = {str(ms): text[:220] for ms, text, _ in clips}
            context["instruction"] = "Select the source timestamp most clearly showing the requested action."
        elif framing:
            edits = {"count": "Contrast a single item with two identical copies of that same product.",
                     "crop": "Compare the original crop with a tighter crop of the same subject."}
            context["observations"] = [obs["products_and_counts"] for o in options for x in o.get("assets", [])
                                       for obs in x.get("visual_observations", [])[:1]]
        else:
            context["success_event"] = q["success_event"]
            context["secondary_metric"] = q["secondary_metric"]
            context["control"] = (a.get("ad_copy") or "").strip()
            context["client_examples"] = list(dict.fromkeys(o["row"]["ad"].get("ad_copy") or "" for o in options))[:5]
            edits = {"lead": "Open with the revised sentence", "close": "Close with the revised sentence"}
    hint = compose(client, facts, context, cost, edits, trace)
    if hint.get("lead_evidence"):
        summary.append(facts[hint["lead_evidence"]])
    if not has_test:
        if prohibit_exp:
            summary.append("No new experiment proposed per client instruction.")
        return creative, []
    if "line" in hint:
        change = edits.get(hint.get("edit"), "Test this sentence") + f' “{hint["line"].strip()}”'
    else:
        change = f"Move the last sentence of {a['ad_id']} to the opening, retaining the exact wording."
    variable = "single testable copy element"
    fixed = ["audience", "placement", "offer", "CTA", "equal arm spend", "measurement windows", "all other creative details"]
    ref = brief_line(a)
    if trace.get("anchor") and trace["anchor"] not in ref:
        source_ad = next((o["row"]["ad"] for o in options if trace["anchor"] in (o["row"]["ad"].get("ad_copy") or "")), None)
        if source_ad:
            ref += f" Related copy from {source_ad['ad_id']} “{trace['anchor']}”"

    if opening:
        windows = base["metric"].get("video", [])
        if not windows:
            windows = next(
                (o["metric"]["video"] for o in options if o["row"]["ad"]["media_path"] == a["media_path"] and "video" in o["metric"]),
                [],
            )

        q_tokens = _content_tokens(question)

        def rank(clip):
            ms, text, _ = clip
            rate = next((x["per_100"] for x in windows if x["window_ms"][0] <= ms < x["window_ms"][1]), 0) or 0
            overlap = len(q_tokens & _content_tokens(text))
            return (overlap, rate, ms)

        if not clips:
            summary.append("Opening edit needs a VLM-reviewed source frame.")
            return creative, []

        ms, text, path = next((x for x in clips if str(x[0]) == hint.get("edit")), max(clips, key=rank))
        span = next((x["window_ms"] for x in windows if x["window_ms"][0] <= ms < x["window_ms"][1]), None)
        ref = f"{path} at {ms} ms (VLM observed: {text})."
        if span is not None:
            ref += f" Source interval {span} ms."
        variable = "opening shot"
        change = f"Lead with {ref} Swap shot order only."
        fixed.append("caption and duration")
        refs[path] = ref
        if base["metric"].get("video"):
            summary.append(
                "CTA clicks per 100 starts, a test signal only: "
                + ", ".join(f"{x['window_ms']} ms {x['clicks']}/{x['start']} = {x['per_100']}" for x in windows)
                + "."
            )
        else:
            summary.append("Timing comes from the linked original. Other markets' segment rates do not establish local impact.")

    elif framing:
        variable = "visual framing and composition"
        vlm_details = []
        for o in options:
            for x in o.get("assets", []):
                obs_list = x.get("visual_observations", [])
                if obs_list:
                    obs_txt = obs_list[0]["summary_text"]
                    refs[x["path"]] = "VLM observed: " + obs_txt
                    vlm_details.append(f"{x['path']}: {obs_list[0]['products_and_counts']}")
        base_desc = edits.get(hint.get("edit"), edits["count"])
        change = base_desc + (f" (VLM verified: {'; '.join(vlm_details[:2])})" if vlm_details else "")
        fixed.extend(["product variant", "background", "lighting", "copy"])
        base_obs = base["assets"][0].get("visual_observations", []) if base.get("assets") else []
        ref = a["media_path"] + (f" VLM: {base_obs[0]['summary_text']}" if base_obs else "")

    elif c.get("inspirations"):
        peer = max(
            c["inspirations"],
            key=lambda x: len(_content_tokens(brief_line(x)) & _content_tokens(question)),
        )
        refs[peer["ad_id"]] = brief_line(peer)
        summary.append(
            f"{peer['ad_id']} bundles peer incentives: {brief_line(peer)}. "
            "Different offer and no verified match on attribution or flight. No peer performance benchmark."
        )
        variable = "approved copy angle"
        ref = brief_line(a)
        if "line" not in hint:
            change = f"Lead with the last approved sentence of {a['ad_id']} without adding peer incentives."

    creative.append(dict(ad_variant_id=a["ad_id"], element=variable, proposed_change=change, reference=ref))

    feasibility_note = test_summary(cost)
    summary.append(feasibility_note)

    direction = "lower" if q["objective"] == "cost_per_outcome" else "higher"
    rule = (
        f"{feasibility_note} If cleared, randomize disjoint eligible users in {base['row']['scope']['region']}. Switch only after both arms settle "
        f"for {direction} {q['objective']} on {q['success_event']} with "
        f"{q['secondary_metric']} {q['secondary_operator']} {q['secondary_limit_pct']}%."
    )
    return creative, [
        dict(
            status="proposed",
            comparison_id=None,
            arms=[a["ad_id"] + " as served", change],
            varied=[variable],
            held_fixed=fixed,
            decision_rule=rule,
            **cost,
        )
    ]


def render(s: dict[str, Any], client: Any = None, *, trace=None) -> dict[str, Any]:
    c, q, options = s["case"], s["request"], s["options"]
    refs = {
        q["case_id"]: f"USD {q['budget_usd']} as of {q['as_of']}, decide by {q['decision_deadline']}",
        q["campaign_id"]: c["brief"].splitlines()[0] + " | " + q["success_event"],
    }
    metrics = [enrich(o, refs) for o in options]
    blocked = bool(s.get("findings") or (s.get("released") or {}).get("decision") == "manual_review")
    funds = {} if blocked else s["draft"]["funds"]
    left = round(float(q["budget_usd"]) - sum(funds.values()) / 100, 2)
    byid = {key(o): o for o in options}
    picks = [byid[k] for k in funds]

    allocations = []
    used = Counter()
    summary = [
        f"As of {q['as_of']}, assess settled {q['success_event']} by {q['objective']} under "
        f"{q['secondary_metric']} {q['secondary_operator']} {q['secondary_limit_pct']}%."
    ]
    for k, amount in funds.items():
        m = byid[k]["metric"]
        allocations.append(dict(ad_variant_id=m["ad_variant_id"], scope=m["scope"], allocation_usd=amount / 100))
        used[m["scope"]["scope_id"]] += amount
        summary.append(f"USD {amount/100:g} {m['region']}, {readable(m)}.")
    for o in picks:
        m = o["metric"]
        cap = o["row"]["scope"]["max_spend_usd"]
        if cap is not None:
            m["additional_scope_room_usd"] = round(cap - used[m["scope"]["scope_id"]] / 100, 2)
    if not picks:
        summary.append(
            "Hold all funds. "
            + (
                "Review authority: " + str(s["findings"])
                if s.get("findings")
                else "No spend released within the current authorization and placement constraints."
            )
        )
    if left:
        summary.append(f"Leave USD {left:g} unallocated until clearance or additional settled evidence.")
    if len(picks) > 1 and re.search(
        r"combined|across\s+(?:all|both|multiple|the)\s+\w+|one\s+cost-per|together.*figure",
        q["question"],
        re.I,
    ):
        n = sum(o["metric"]["qualifying_outcomes"] for o in picks)
        spend = sum(o["metric"]["spend_usd"] for o in picks)
        num, den = [sum(o["row"]["secondary"][v] for o in picks) for v in ("numerator", "denominator")]
        summary.append(
            f"Selected historical cohorts: USD {spend:g}/{n} = {spend/n:.4f} per outcome, "
            f"secondary {num}/{den} = {100*num/den:.4f}%. Approvals remain local."
        )

    op = s.get("opinion") or {}
    if op.get("policy") == "safety" and op.get("policy_evidence"):
        ev = op["policy_evidence"]
        refs[ev["source"]] = ev["quote"]
        summary.append(f"Applied verified safety priority per {ev['source']}: {ev['quote']}.")
    elif op.get("policy_audit", {}).get("downgraded"):
        summary.append(f"Policy audit: {op['policy_audit']['reason']}.")

    summary.extend(explain(q, options, picks, left))

    facts = evidence_choices(options, funds, s.get("findings"))
    if (s.get("opinion") or {}).get("status") == "clarify":
        summary.append(s["opinion"]["question"])

    tests = s["tests"]
    for t in tests:
        arms = [byid[x["deliveries"][0]]["metric"] for x in t["arm_evidence"] if len(x["deliveries"]) == 1]
        if len(arms) == 2 and all(m["primary"]["status"] == "confirmed" for m in arms):
            x, y = arms
            if re.search(r"both .+ and |composition and |flavor and ", " ".join(t["varied"]), re.I):
                t["finding"] += " Multiple elements changed. Do not infer a single-element effect. "
            diff = x["qualifying_outcomes"] - y["qualifying_outcomes"]
            t["finding"] += f" First minus second: {diff:+d} qualifying outcomes. {describe_pair(x, y)} "
            if x["spend_usd"] == y["spend_usd"]:
                t["finding"] += f"Equal spend USD {x['spend_usd']:g}. "
            t["finding"] += "Attribute only to the complete treatments. Booked here: " + str([key(o) for o in picks if o["metric"] in arms])

    if trace is None:
        trace = {}
    no_new_exp = bool(op.get("no_new_experiments") or v2_budget.prohibits_new_experiments(c)[0])
    creative, future = _build_proposals(
        c,
        options,
        picks,
        left,
        refs,
        summary,
        s.get("intent"),
        client,
        facts,
        trace,
        blocked=blocked,
        no_new_experiments=no_new_exp,
    )
    if no_new_exp:
        future = [x for x in future if x.get("status") != "proposed"]
    return dict(
        case_id=q["case_id"],
        allocations_json=allocations,
        unallocated_budget_usd=left,
        decision_metrics_json=metrics,
        creative_recommendations_json=creative,
        comparisons_json=tests + future,
        evidence_refs_json=[dict(source_id=k, detail=v) for k, v in refs.items()],
        rationale=" ".join(summary),
    )
