"""Unified Agentic Campaign Decision Graph (portable zero-external-dep StateGraph).

Flow:
  START -> snapshot (SQLite as_of isolation)
        -> intent_parse (Real Local LLM: open-ended NL intent, policy, colloquial constraints)
        -> visual_and_contracts (Pillow images + OpenCV videos + Real Local VLM)
        -> authorization (Exact integer-cent guardrails + verified LLM open-NL bridge)
        -> agent_decide (Real Local LLM Strategy Agent + exact integer-cent allocator)
        -> independent_audit (Independent hard-constraint & policy provenance verifier)
           |-- if findings and attempt < 3 -> agent_decide (Agent self-correction with exact violations!)
           +-- else -> release_gate (fail-closed final gate) -> report (LLM rationale + 8-col output) -> END
"""
import json
import re
from typing import Any, TypedDict

import source  # noqa: F401 - initializes package & guardrails sys.path
from analysis_tools import candidate, comparisons, latest
import audit
from budget import Unclear
from graph_runtime import END, START, StateGraph

import funding
import intent_agent
import report
import vision_agent


class UnifiedState(TypedDict, total=False):
    request: dict
    case: dict
    intent: dict
    options: list
    tests: list
    financial: dict
    opinion: dict
    llm_budget_audit: dict
    agent_choice: dict
    draft: dict
    findings: list
    attempt: int
    audit_history: list
    released: dict
    result: dict
    telemetry: dict
    report_audit: dict


def _matches_creative_exclusion(exclusion_text: str, option: dict[str, Any]) -> bool:
    """General matcher checking whether an option's creative matches a client's local creative exclusion."""
    if not exclusion_text or not exclusion_text.strip():
        return False
    ex = exclusion_text.casefold()
    ad = option["row"]["ad"]
    ad_id = (ad.get("ad_id") or "").casefold()
    if ad_id and re.search(rf"\b{re.escape(ad_id)}\b", ex):
        return True

    wants_vertical = any(w in ex for w in ("vertical", "portrait", "9:16", "竖版", "竖屏"))
    wants_horizontal = any(w in ex for w in ("horizontal", "landscape", "16:9", "横版", "横屏"))
    wants_square = any(w in ex for w in ("square", "1:1", "方形", "正方"))
    wants_video = any(w in ex for w in ("video", "reel", "bumper", "视频", "短视频", "长视频", "贴片"))
    wants_still = any(w in ex for w in ("still", "image", "photo", "poster", "static", "图片", "海报", "静态", "图文"))
    dur_m = re.search(r"(\d+)\s*(?:s|sec|second|seconds|秒)", ex)
    target_sec = int(dur_m.group(1)) if dur_m else None

    # Require at least one concrete media/format attribute before excluding.
    if not any((wants_vertical, wants_horizontal, wants_square, wants_video, wants_still, target_sec is not None)):
        return False

    for asset in option.get("assets", []):
        is_video = asset.get("media_type") == "video"
        is_image = asset.get("media_type") == "image"
        frames = asset.get("frames") or []
        is_vertical = any(f.get("height", 0) > f.get("width", 0) for f in frames)
        is_horizontal = any(f.get("width", 0) > f.get("height", 0) for f in frames)
        is_square = any(f.get("width", 0) > 0 and f.get("width", 0) == f.get("height", 0) for f in frames)
        dur_ms = asset.get("duration_ms")
        dur_match = (
            target_sec is not None
            and dur_ms is not None
            and abs(dur_ms - target_sec * 1000) <= 2500
        )

        # Check all specified attributes conjunctively so '15s vertical video' only excludes matching assets.
        checks = []
        if wants_video and not wants_still:
            checks.append(is_video)
        elif wants_still and not wants_video:
            checks.append(is_image)
        if wants_vertical:
            checks.append(is_vertical)
        if wants_horizontal:
            checks.append(is_horizontal)
        if wants_square:
            checks.append(is_square)
        if target_sec is not None:
            checks.append(is_video and dur_match)
        if checks and all(checks):
            return True
    return False


def _ask_strategy_agent(
    client: Any,
    case: dict[str, Any],
    options: list[dict[str, Any]],
    op: dict[str, Any],
    intent: dict[str, Any],
    feedback: list[str],
    attempt: int,
) -> dict[str, Any]:
    """Real LLM Strategy Decision Agent choosing policy execution, priority order, and hold/fund."""
    eligible_rows = []
    for idx, o in enumerate(sorted(options, key=lambda x: -x["score"]), 1):
        m = o["metric"]
        k = m["delivery_id"]
        if k not in op.get("eligible", {}) or o["issues"]:
            continue
        eligible_rows.append(
            {
                "delivery_id": k,
                "ad_id": m["ad_variant_id"],
                "region": o["row"]["scope"]["region"],
                "yield_rank": idx,
                "yield_score_higher_is_better": round(float(o["score"]), 6),
                "primary_metric_value": m["primary"]["value"],
                "secondary_pct": round(float(m["secondary"]["value"]), 4) if m["secondary"]["value"] is not None else None,
                "cap_cents": op["limits"].get(k, 0),
                "scope_cap_usd": o["row"]["scope"]["max_spend_usd"],
                "indivisible_block": bool(o["block"]),
                "vlm_summary": [
                    obs["products_and_counts"]
                    for a in o.get("assets", [])
                    for obs in a.get("visual_observations", [])[:1]
                ],
            }
        )
    for rank_i, row in enumerate(eligible_rows, 1):
        row["yield_rank"] = rank_i
    by_risk = sorted(
        eligible_rows,
        key=lambda r: (r["secondary_pct"] if r["secondary_pct"] is not None else 999.0, r["yield_rank"]),
    )
    for rank_i, row in enumerate(by_risk, 1):
        row["lowest_risk_rank"] = rank_i

    if not getattr(client, "agentic_llm_used", False):
        if not eligible_rows or op["ceiling"] <= 0 or op["policy"] == "pause":
            return {
                "decision": "hold",
                "strategy": "hold",
                "focus_delivery_id": "",
                "cited_direction_refs": [],
                "decision_summary": "Hold funds: zero ceiling, pause policy, or no eligible settled placements.",
            }
        if op["policy"] == "safety":
            ordered = sorted(
                eligible_rows,
                key=lambda r: (
                    r["secondary_pct"] if r["secondary_pct"] is not None else 999.0,
                    -r["yield_score_higher_is_better"],
                ),
            )
            refs = [d["ref"] for d in op.get("directions", [])]
            return {
                "decision": "fund",
                "strategy": "safety_priority",
                "focus_delivery_id": ordered[0]["delivery_id"],
                "cited_direction_refs": refs,
                "decision_summary": "Prioritize lowest secondary risk per verified approved direction.",
            }
        if op["policy"] == "even":
            return {
                "decision": "fund",
                "strategy": "even_split",
                "focus_delivery_id": "",
                "cited_direction_refs": [d["ref"] for d in op.get("directions", [])],
                "decision_summary": "Distribute evenly across eligible placements.",
            }
        return {
            "decision": "fund",
            "strategy": "rank_fill",
            "focus_delivery_id": eligible_rows[0]["delivery_id"],
            "cited_direction_refs": [d["ref"] for d in op.get("directions", [])],
            "decision_summary": "Rank eligible settled placements by historical yield up to verified caps.",
        }

    q = case["request"]
    payload = {
        "attempt": attempt,
        "previous_audit_feedback": feedback,
        "as_of": q["as_of"],
        "objective": q["objective"],
        "success_event": q["success_event"],
        "secondary_limit": f"{q['secondary_metric']} {q['secondary_operator']} {q['secondary_limit_pct']}%",
        "authorized_ceiling_cents": op["ceiling"],
        "channel_limits_cents": op.get("channel_limits") or {},
        "no_new_experiments": bool(op.get("no_new_experiments")),
        "wallet_cents": funding.cents(q["budget_usd"]),
        "placement_limit": op["placement_limit"]["maximum"] if op.get("placement_limit") else None,
        "verified_policy": op["policy"],
        "policy_evidence": op.get("policy_evidence"),
        "approved_directions": [{"ref": d["ref"], "text": d["text"]} for d in op.get("directions", [])],
        "eligible_candidates": eligible_rows,
        "decision_focus": (intent or {}).get("decision_focus", ""),
    }
    prompt = (
        "You are the campaign allocation decision agent. Decide the allocation action, strategy, "
        "cited approved direction refs, and concise business summary strictly honoring verified_policy, "
        "authorized_ceiling_cents, and any previous_audit_feedback:\n"
        "- If verified_policy=='pause' OR authorized_ceiling_cents==0 OR eligible_candidates is empty: "
        "return decision='hold', strategy='hold', focus_delivery_id='', cited_direction_refs=[].\n"
        "- If verified_policy=='safety': return decision='fund', strategy='safety_priority', "
        "focus_delivery_id set to the delivery_id with lowest_risk_rank==1, and include the supporting direction ref in cited_direction_refs.\n"
        "- If verified_policy=='even': return decision='fund', strategy='even_split', focus_delivery_id='', "
        "and cite any supporting direction ref in cited_direction_refs.\n"
        "- Otherwise (verified_policy in ['efficiency','flexible']): return decision='fund', strategy='rank_fill', "
        "focus_delivery_id set to the delivery_id with yield_rank==1 (the deterministic allocation tool will fill "
        "eligible placements in exact primary-yield order up to verified caps).\n"
        "- If previous_audit_feedback is non-empty, carefully fix the exact violation reported in previous_audit_feedback!\n"
        f"\nCONTEXT:\n{json.dumps(payload, ensure_ascii=False)}"
    )
    role_name = "strategy_agent" if attempt == 1 else "strategy_revise"
    valid_ids = [r["delivery_id"] for r in eligible_rows]
    dir_refs = [d["ref"] for d in op.get("directions", [])]
    dyn_schema = {
        "type": "object",
        "properties": {
            "decision": {"type": "string", "enum": ["fund", "hold", "clarify"]},
            "strategy": {
                "type": "string",
                "enum": ["rank_fill", "focus_single", "even_split", "safety_priority", "hold"],
            },
            "focus_delivery_id": {"type": "string", "enum": [""] + valid_ids},
            "cited_direction_refs": {
                "type": "array",
                "items": {"type": "string", "enum": dir_refs} if dir_refs else {"type": "string"},
                "maxItems": len(dir_refs),
            },
            "decision_summary": {"type": "string", "minLength": 8, "maxLength": 260},
        },
        "required": [
            "decision",
            "strategy",
            "focus_delivery_id",
            "cited_direction_refs",
            "decision_summary",
        ],
        "additionalProperties": False,
    }
    return client.ask_json(
        role=role_name,
        system_prompt=(
            "You are a disciplined campaign allocation agent. Select strategies and delivery priorities "
            "strictly from eligible_candidates. Never invent delivery IDs or violate guardrails. Return strict JSON."
        ),
        user_text=prompt,
        schema=dyn_schema,
        max_tokens=260,
        temperature=0.0,
        seed=17 + attempt,
    )


def build_graph(
    db: source.Sample,
    client: Any,
    *,
    allow_custom_request: bool = False,
    force_vlm_describe: bool = False,
    run_llm_coverage: bool = False,
    recovery_hold: bool = False,
):
    """Compile the unified agentic decision StateGraph."""

    def node_snapshot(s: UnifiedState) -> dict:
        q = s["request"]
        client.begin_case(q["case_id"])
        case = db.retrieve(q, allow_custom_request=allow_custom_request)
        return dict(case=case, attempt=0, audit_history=[], findings=[])

    def node_intent_parse(s: UnifiedState) -> dict:
        intent = intent_agent.extract_intent(client, s["case"])
        return dict(intent=intent)

    def node_visual_and_contracts(s: UnifiedState) -> dict:
        c = s["case"]
        q = c["request"]
        intent = s.get("intent") or {}
        options = [candidate(q, r) for r in c["records"]]
        tests = comparisons(q, options)

        cue = q["question"] if "placement approval requires" in q["question"].lower() else ""
        if not cue and intent.get("visual_requirement"):
            if vision_agent.VISUAL_CONTRACT_RE.search(q["question"]):
                cue = q["question"]

        raw_excl = (intent.get("creative_exclusion") or "").strip()
        creative_excl = ""
        # Provenance audit: only enforce an LLM-extracted creative_exclusion if it is verbatim grounded
        # in the request or an active approved direction AND actually contains an exclusion cue.
        if raw_excl and funding._quote_in_sources(raw_excl, c) and re.search(
            r"\b(?:do\s+not|don['’]t|never|avoid|skip|exclude|pause|stop|drop|cut|disable|without|no)\b|"
            r"不要|不投|禁止|切勿|勿|跳过|排除|停掉|暂停",
            raw_excl,
            re.I,
        ):
            creative_excl = raw_excl
        elif funding.v2_budget.CREATIVE_EXCLUSION.search(q["question"]):
            creative_excl = q["question"]

        for o in options:
            r = o["row"]
            assets, blocked, verdicts = vision_agent.check_media_and_semantics(
                r,
                question=q["question"],
                cue=cue,
                client=client,
                force_vlm_describe=force_vlm_describe,
                data_dir=db.data_dir,
            )
            o["assets"] = assets
            o["blocked"] = list(blocked)
            o["visual_verdicts"] = verdicts
            o["issues"].extend(o["blocked"])
            if creative_excl and _matches_creative_exclusion(creative_excl, o):
                o["blocked"].append("excluded by client creative filter")
                o["issues"].append("excluded by client creative filter")
            if not o["issues"] and q["objective"] == "net_value":
                o["score"] = o["metric"]["primary"]["value"] / o["metric"]["spend_usd"]
            if (
                len(
                    [
                        x
                        for x in r["limits"]
                        if (x["effective_on"], x["reported_on"])
                        == (latest(r)["effective_on"], latest(r)["reported_on"])
                    ]
                )
                > 1
            ):
                o["issues"].append("ambiguous clearance")
        return dict(options=options, tests=tests)

    def node_authorization(s: UnifiedState) -> dict:
        if recovery_hold:
            # Rebuild evidence, but make the hold binding BEFORE rendering
            # creative, comparisons, cap room and the client explanation.
            return dict(findings=["Runtime failure. Review before releasing any funds."])
        try:
            fin = funding.adapt(s["case"], s["options"])
            v2_model = client.v2_model_adapter() if getattr(client, "agentic_llm_used", False) else None
            op, llm_budget_audit = funding.build_authorization_opinion(
                fin,
                s["case"],
                s.get("intent"),
                v2_model=v2_model,
                run_llm_coverage=run_llm_coverage,
            )
            if op.get("status") == "clarify":
                return dict(financial=fin, opinion=op, findings=[op["budget_issue"]], llm_budget_audit=llm_budget_audit)
            return dict(financial=fin, opinion=op, llm_budget_audit=llm_budget_audit, findings=[])
        except Unclear as exc:
            return dict(findings=[exc.detail], llm_budget_audit={"unclear": exc.detail})

    def node_agent_decide(s: UnifiedState) -> dict:
        attempt = s.get("attempt", 0) + 1
        prev_findings = list(s.get("findings") or [])
        choice = _ask_strategy_agent(
            client,
            s["case"],
            s["options"],
            s["opinion"],
            s.get("intent") or {},
            prev_findings,
            attempt,
        )
        draft = funding.compute_allocation_from_agent_choice(
            s["financial"], s["opinion"], s["options"], choice
        )
        return dict(attempt=attempt, agent_choice=choice, draft=draft)

    def node_independent_audit(s: UnifiedState) -> dict:
        findings = funding.independent_compare(s["financial"], s["opinion"], s["draft"], options=s["options"])
        history = list(s.get("audit_history") or [])
        history.append(
            {
                "attempt": s.get("attempt", 1),
                "strategy": s["agent_choice"].get("strategy"),
                "funds": dict(s["draft"]["funds"]),
                "findings": list(findings),
            }
        )
        return dict(findings=findings, audit_history=history)

    def node_release_gate(s: UnifiedState) -> dict:
        findings = list(s.get("findings") or [])
        op = s.get("opinion") or {}
        draft = s.get("draft") or {}
        if op and draft:
            money = draft.get("funds") or {}
            if isinstance(money, dict) and money:
                if sum(money.values()) > op.get("ceiling", 0):
                    findings.append("combined authorization or balance violated")
                if any(amt > op.get("limits", {}).get(k, 0) for k, amt in money.items()):
                    findings.append("check approved placements, risk and caps")
            findings.extend(audit.channel_cap_findings(op, draft))
            findings.extend(audit.experiment_prohibition_findings(op, draft))
            findings = sorted(set(findings))
        if findings:
            released = {"decision": "manual_review", "recommendation": None, "findings": findings}
        else:
            released = {
                "decision": "recommend" if draft.get("funds") else "hold",
                "recommendation": draft,
                "findings": [],
            }
        return dict(findings=findings, released=released)

    def node_report(s: UnifiedState) -> dict:
        trace = {}
        out = report.render(s, client=client, trace=trace)
        telemetry = client.case_summary(s["request"]["case_id"])
        return dict(result=out, telemetry=telemetry, report_audit=trace)

    def after_auth(s: UnifiedState) -> str:
        return "release_gate" if s.get("findings") else "agent_decide"

    def after_audit(s: UnifiedState) -> str:
        if s.get("findings") and s.get("attempt", 1) < 3 and getattr(client, "agentic_llm_used", False):
            return "agent_decide"
        return "release_gate"

    g = StateGraph(UnifiedState)
    g.add_node("snapshot", node_snapshot)
    g.add_node("intent_parse", node_intent_parse)
    g.add_node("visual_and_contracts", node_visual_and_contracts)
    g.add_node("authorization", node_authorization)
    g.add_node("agent_decide", node_agent_decide)
    g.add_node("independent_audit", node_independent_audit)
    g.add_node("release_gate", node_release_gate)
    g.add_node("report", node_report)

    g.add_edge(START, "snapshot")
    g.add_edge("snapshot", "intent_parse")
    g.add_edge("intent_parse", "visual_and_contracts")
    g.add_edge("visual_and_contracts", "authorization")
    g.add_conditional_edges("authorization", after_auth, ["release_gate", "agent_decide"])
    g.add_edge("agent_decide", "independent_audit")
    g.add_conditional_edges("independent_audit", after_audit, ["agent_decide", "release_gate"])
    g.add_edge("release_gate", "report")
    g.add_edge("report", END)
    return g.compile()
