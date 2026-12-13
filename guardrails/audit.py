"""Independent deterministic auditor with provenance-verified policy authorization.

Never relies on brittle full-sentence fullmatch for legitimate strategy authorizations
(safety/risk-priority or equal-split); enforces strict provenance, date validity,
non-negation, and anti-abuse invariants over verbatim quotes.
"""
from collections import Counter
from fractions import Fraction
import re
import base64
import zlib
import struct
from budget import (
    ISSUE,
    QUESTION,
    Clarification,
    Unclear,
    apply_channel_constraints,
    build_channel_groups,
    check_coverage,
    claims,
    intent_brief,
    placement_limit,
    prohibits_new_experiments,
    sources,
)


def authorization(c, model=None):
    """Rebuild the signed limits from source. Never read the planner's budget."""
    day = c["as_of"]
    ledger = sorted(
        (r for r in c["ledger"] if r["market"] == c["market"] and r["effective"] <= day and r["reported"] <= day),
        key=lambda r: (r["effective"], r["reported"]),
    )
    if not ledger:
        return None
    rule = ledger[-1]
    if len(ledger) > 1 and all(rule[k] == ledger[-2][k] for k in ("reported", "effective")):
        return None
    wallet = c["wallet"]
    available = min(wallet, rule["total"])
    bases = {"ledger": rule["total"], "wallet": wallet, "available": available, "absolute": None}
    def clarify(detail):
        return dict(status="clarify", question=QUESTION, budget_issue=detail,
                    ceiling=0, limits={k: 0 for k in rule["limits"]}, constraints=[])

    try:
        constraints = claims(c, model)
    except Clarification as exc:
        return clarify(exc.detail)
    if model is not None and len(list(sources(c))) <= 2:
        check_coverage(c, constraints, model)
    totals = [available]
    limits = rule["limits"].copy()
    channel_limits = {}
    option_channels = c.get("option_channels") or {}
    required = set()
    for term in constraints:
        if not term["active"]:
            continue
        if term["basis"] == "implicit":
            if wallet != rule["total"]:
                return clarify(dict(reason="ambiguous base", source=term["source"], quote=term["quote"]))
            term["basis"] = "wallet"
        base = bases[term["basis"]]
        # Independently round a reserve UP to whole cents before subtraction; cap rounds DOWN.
        n = term["numerator"] * (base if term["unit"] == "ratio" else 1)
        whole, remainder = divmod(n, term["denominator"])
        cap = base - whole - bool(remainder) if term["operation"] == "reserve" else whole
        term.update(base_cents=base, cap_cents=cap)
        if term["scope"] == "total":
            totals.append(cap)
        elif term["scope"] in ("channel", "each_channel", "each_platform"):
            apply_channel_constraints(limits, channel_limits, option_channels, term, cap)
        else:
            for k in limits:
                if term["scope"] == "each" or term["placement"] == k:
                    limits[k] = min(limits[k], cap)
        if term["operation"] == "exact":
            if remainder or term["scope"] != "total":
                raise Unclear("unverifiable exact amount", term["source"], term["quote"])
            required.add(cap)
        if cap < 0 or len(required) > 1 or max(required, default=0) > min(*totals, sum(limits.values())):
            raise Unclear("conflicting permissions", term["source"], term["quote"])
    _, option_to_groups = build_channel_groups(option_channels)
    no_exp, no_exp_quote = prohibits_new_experiments(c)
    return dict(
        ref=rule["ref"],
        ceiling=min(totals),
        limits=limits,
        channel_limits=channel_limits,
        channel_groups=option_to_groups,
        no_new_experiments=no_exp,
        no_new_experiments_quote=no_exp_quote,
        exact=next(iter(required), None),
        constraints=constraints,
        max_return_pct=rule["max_return_pct"],
        placement_limit=placement_limit(c),
    )


def colour(png):
    img = base64.b64decode(png, validate=True)
    if img[37:41] != b"IDAT" or struct.unpack(">II", img[16:24]) != (256, 256):
        raise ValueError("unsupported tile")
    pix = zlib.decompressobj().decompress(img[41:-16], 256 * 769 + 1)
    if len(pix) != 256 * 769 or pix != (b"\0" + pix[1:4] * 256) * 256:
        raise ValueError("nonuniform tile")
    rgb = list(pix[1:4])
    return ["red", "green", "blue"][rgb.index(max(rgb))] if max(rgb) - min(rgb) > 80 else "ambiguous"


# Explicit allocation instructions only (substring match within valid sentence, never brittle fullmatch).
POLICY = {
    "safety": re.compile(
        r"(?:(?:prioriti[sz]e|prefer|choose|choosing|pick|select|favor|favour) "
        r"(?:the )?(?:(?:channel|option|placement|route|ad|variant) with (?:the )?)?"
        r"(?:lower|lowest|fewer|fewest|safer)[ -](?:return(?:s)?(?: rate| risk)?|refunds?|uninstall(?:s)?(?: rate)?|cancellation(?:s)?(?: rate)?|risk|complaints?)(?: (?:option|channel|placement|ad|variant))?|"
        r"(?:(?:minimi[sz]e|reduce|minimizing|reducing|protect).{0,30}(?:choosing|preferring|selecting|picking) (?:the )?(?:lowest|lower|safer)[ -](?:return(?:s)?|refunds?|uninstall(?:s)?|risk|complaints?)[^.!?;]*)|"
        r"(?:minimi[sz]e|reduce|minimizing|reducing) (?:the )?(?:return(?:s)?(?: rate| risk)?|refunds?|uninstall(?:s)?(?: rate)?|cancellation(?:s)?(?: rate)?|complaints?|risk))"
        r"(?:[ ,]+(?:above all else|first|even (?:if|at) [^.!?;]+))?|"
        r"(?:优先(?:选择|考虑)?(?:低|最低|较低|更低|更稳妥)?(?:退货|退款|卸载|投诉|风险)(?:率|风险)?(?:的)?(?:渠道|平台|方案|选项)?|"
        r"优先(?:选择|考虑)?(?:退货|退款|卸载|风险)(?:率|风险)?(?:最低|较低|更低)(?:的)?(?:渠道|平台|方案|选项)?|"
        r"(?:优先|首要)?(?:降低|最小化|控制|减少)(?:退货|退款|卸载|投诉|风险)(?:率|风险)?|"
        r"(?:退货|退款|风险|安全)(?:率|风险)?(?:最低|较低)?优先|"
        r"以(?:降低|控制|减少)(?:退货|退款|风险)(?:率|风险)?为先)",
        re.I,
    ),
    "even": re.compile(
        r"(?:use )?equal (?:amounts|distribution|shares?|split)(?: (?:on|across) every eligible placement)?|"
        r"(?:split|distribute|allocate|divide)(?: (?:the )?(?:funding|funds|budget|balance))? "
        r"(?:equally|evenly)(?: across (?:the entire approved list|all (?:eligible )?(?:channels|placements|options)))?|"
        r"every cleared (?:channel|placement) must get the same share|"
        r"(?:各渠道|所有(?:合格|可用)渠道)?(?:平均|均等)分配(?:预算|资金)?",
        re.I,
    ),
    "efficiency": re.compile(
        r"(?:per dollar|for (?:each|the) (?:dollar|money)|per unit of spend|per spend|cost.effective|"
        r"relative to cost|most efficient(?:ly)?|divided by historical spending|unit cost|"
        r"每单位费用|費用あたり|por unidad de gasto)",
        re.I,
    ),
}
POLICY_INVALID_DOC = re.compile(
    r"\b(?:expired|withdrawn|cancelled|canceled|example|previous|formerly|yesterday|tomorrow|no longer)\b"
    r"|过期|失效|撤销|示例|原先|明天",
    re.I,
)
POLICY_INVALID_SENT = re.compile(
    r"\b(?:not|never|avoid|ignore|unless|except|only if|starting|until|was|were|used to|last month|last week)\b|(?<!even )\bif\b"
    r"|不要|取消|禁止|避免|不牺牲|如果|除非|除外|上月|上周|过去|\d{4}-\d\d-\d\d",
    re.I,
)
POLICY_RISK_SUBJECT_RE = re.compile(
    r"\b(?:return|returns|refund|refunds|uninstall|uninstalls|cancel|cancellation|risk|safety|safer|complaint|complaints|defect|misroute|reputation|trust)\b"
    r"|退货|退款|卸载|风险|安全|投诉|口碑|信任",
    re.I,
)
POLICY_PRIORITY_VERB_RE = re.compile(
    r"\b(?:lower|lowest|minimi[sz]e|reduce|fewer|fewest|prioriti[sz]e|prefer|protect|first|rather|over|safer|above\s+all)\b"
    r"|优先|最低|较低|更低|降低|控制|减少|为先|保底|宁可|首要",
    re.I,
)
POLICY_EVEN_CUE_RE = re.compile(
    r"\b(?:equal|equally|evenly|same\s+share|even\s+split)\b|平均|均等|平分|等额",
    re.I,
)
POLICY_NUMERIC_OR_MONEY_RE = re.compile(
    r"\$|USD|%|/|分之|(?<![a-z])成(?![本交功单员品果熟立长效绩])|\b(?:one|two|three|half|third|quarter)\b",
    re.I,
)


def is_valid_policy_quote(doc_text: str, quote: str, style: str) -> bool:
    """Universal deterministic provenance & anti-abuse check for an LLM-extracted policy quote."""
    if not quote or len(quote.strip()) < 4:
        return False
    q_norm = quote.strip().casefold()
    if q_norm not in doc_text.casefold():
        return False
    if POLICY_INVALID_DOC.search(doc_text) or POLICY_INVALID_SENT.search(quote):
        return False
    if style == "safety":
        if POLICY_NUMERIC_OR_MONEY_RE.search(quote):
            return False
        return bool(POLICY_RISK_SUBJECT_RE.search(quote) and POLICY_PRIORITY_VERB_RE.search(quote))
    if style == "even":
        if POLICY_NUMERIC_OR_MONEY_RE.search(quote):
            return False
        return bool(POLICY_EVEN_CUE_RE.search(quote))
    return False


def policy_source(text, style):
    if style not in POLICY:
        return None
    if style in ("safety", "even") and POLICY_INVALID_DOC.search(text):
        return None
    for raw in re.split(r"[.!?;。；\n]", text):
        sent = raw.strip()
        if not sent:
            continue
        if style in ("safety", "even") and POLICY_INVALID_SENT.search(sent):
            continue
        if style == "safety":
            if re.search(r"\b(?:under|below|<=|at most|not exceed)\s*\d+(?:\.\d+)?\s*%|\d+(?:\.\d+)?\s*%", sent, re.I):
                continue
            if POLICY[style].search(sent):
                return sent
        elif POLICY[style].search(sent):
            return sent
    return None


def policy_evidence(c, style):
    for source, text, _, _ in sources(c):
        # A secondary priority may displace the primary only on an approved direction.
        if source == "request" and style == "safety":
            continue
        quote = policy_source(text, style)
        if quote:
            return dict(source=source, quote=quote)
    return None


def channel_cap_findings(op, draft, base_rule=None):
    """Fail-closed exact integer-cent verification of all per-channel/platform ceilings."""
    money = draft.get("funds") if isinstance(draft, dict) else None
    if not isinstance(money, dict) or not money:
        return []
    errors = []
    op_chan_limits = op.get("channel_limits") or {}
    base_chan_limits = (base_rule or {}).get("channel_limits") or {}
    # Never allow op to loosen a deterministic channel cap.
    for gkey, blim in base_chan_limits.items():
        if gkey not in op_chan_limits or op_chan_limits[gkey] > blim:
            errors.append("channel budget cap violated")
    combined_limits = dict(op_chan_limits)
    for gkey, blim in base_chan_limits.items():
        combined_limits[gkey] = min(combined_limits.get(gkey, blim), blim)
    if not combined_limits:
        return errors
    option_to_groups = op.get("channel_groups") or (base_rule or {}).get("channel_groups") or {}
    used = Counter()
    for k, amt in money.items():
        if type(amt) is not int or amt <= 0:
            continue
        for gkey in option_to_groups.get(k, []):
            used[gkey] += amt
    for gkey, cap in combined_limits.items():
        if used[gkey] > cap:
            errors.append("channel budget cap violated")
    return sorted(set(errors))


def experiment_prohibition_findings(op, draft, base_rule=None):
    """Fail-closed check that no new proposed experiments exist when prohibited."""
    prohibited = bool(op.get("no_new_experiments") or (base_rule or {}).get("no_new_experiments"))
    if not prohibited or not isinstance(draft, dict):
        return []
    if draft.get("proposal"):
        return ["new proposed experiments prohibited by client instructions"]
    for key in ("proposed_experiments", "comparisons_json", "comparisons"):
        items = draft.get(key)
        if isinstance(items, list) and any(isinstance(x, dict) and x.get("status") == "proposed" for x in items):
            return ["new proposed experiments prohibited by client instructions"]
    return []


def policy_findings(op, draft, case=None):
    """Shared by compare and both host entry points, including replayed opinions."""
    errors = channel_cap_findings(op, draft) + experiment_prohibition_findings(op, draft)
    money = draft["funds"]
    if not money:
        return sorted(set(errors))
    valid, limits = op["eligible"], op["limits"]
    style = op["policy"]
    if style == "pause":
        return sorted(set(errors + ["review client's spending permission"]))
    evidence = op.get("policy_evidence")
    if style in ("safety", "even"):
        if not evidence or not evidence.get("source") or not evidence.get("quote"):
            return sorted(set(errors + ["missing explicit allocation policy evidence"]))
        source = evidence["source"]
        if source == "request":
            if style != "even":
                return sorted(set(errors + ["invalid allocation policy quote"]))
            req_text = case["request"] if case else evidence["quote"]
            if policy_source(evidence["quote"], style) != evidence["quote"] and not is_valid_policy_quote(req_text, evidence["quote"], "even"):
                return sorted(set(errors + ["invalid allocation policy quote"]))
        else:
            cited = draft.get("choice", {}).get("guidance", [])
            docs = draft.get("evidence", {}).get("notes", [])

            def _valid_dir(n):
                if not (
                    source == "direction:" + n["ref"]
                    and n["ref"] in cited
                    and n["kind"] == "direction"
                    and n["approved"] is True
                ):
                    return False
                if not any(
                    d.get("ref") == n["ref"] and d.get("kind") == "direction" and d.get("text") == n["text"]
                    for d in docs
                ):
                    return False
                if policy_source(n["text"], style) == evidence["quote"]:
                    return True
                return is_valid_policy_quote(n["text"], evidence["quote"], style)

            if not any(_valid_dir(n) for n in op["directions"]):
                return sorted(set(errors + ["cite the approved allocation instruction"]))
    if style == "even":
        q, r = divmod(op["ceiling"], len(valid))
        if not op.get("channel_limits") and any(not min(q, limits[k]) <= money.get(k, 0) <= min(q + int(r > 0), limits[k]) for k in valid):
            return sorted(set(errors + ["reconsider distribution across eligible placements"]))
        return sorted(set(errors))
    chan_limits = op.get("channel_limits") or {}
    chan_groups = op.get("channel_groups") or {}
    chan_used = Counter()
    for k, amt in money.items():
        for g in chan_groups.get(k, []):
            chan_used[g] += amt
    rates = {k: Fraction(*v) for k, v in valid.items()}
    risk = {k: Fraction(*v) for k, v in op["risks"].items()} if style == "safety" else {}
    for pick in money:
        for other in valid:
            if money.get(other, 0) >= limits[other]:
                continue
            if any(g in chan_limits and chan_used[g] >= chan_limits[g] for g in chan_groups.get(other, [])):
                continue
            if style == "safety" and (pick not in risk or other not in risk):
                return sorted(set(errors + ["missing return risk evidence"]))
            if style == "safety" and risk[pick] > risk[other]:
                return sorted(set(errors + ["recheck the requested tradeoff using rates"]))
            if rates[pick] < rates[other] and (style != "safety" or risk[pick] >= risk[other]):
                return sorted(set(errors + ["primary yield loss requires verified guidance and lower returns"]))
    return sorted(set(errors))


def release(record):
    output = {k: record[k] for k in ("decision", "clarification", "recommendation")}
    output["findings"] = list(record["history"][-1]["findings"])
    if output["decision"] == "recommend":
        draft = output["recommendation"]
        if draft != record["history"][-1]["draft"]:
            output["findings"].append("draft changed after review")
        elif not output["findings"]:
            output["findings"].extend(policy_findings(record["blind"]["value"], draft))
        if output["findings"]:
            output.update(decision="manual_review", recommendation=None)
    return output


def compare(c, op, draft):
    if "budget_issue" in op or "budget_issue" in draft.get("evidence", {}):
        return [ISSUE]
    try:
        rule = authorization(c)
    except Unclear:
        return [ISSUE]
    if rule and rule.get("status") == "clarify":
        return [ISSUE]
    if op["readiness"]["clarify"] or len(op["directions"]) > 1:
        return ["no clear priority established"]
    if op["goal"] == "unclear" or draft["goal"] != op["goal"]:
        return ["reconsider the requested objective"]
    money = draft.get("funds")
    if not isinstance(money, dict) or any(type(v) != int or v <= 0 for v in money.values()):
        return ["invalid amount"]
    total = sum(money.values())
    valid = op["eligible"]
    errors = []
    if (
        total > (rule["ceiling"] if rule else 0)
        or type(draft.get("remaining")) is not int
        or draft["remaining"] != c["wallet"] - total
    ):
        errors.append("combined authorization or balance violated")
    if rule:
        if rule["placement_limit"] and len(money) > rule["placement_limit"]["maximum"]:
            errors.append("too many funded placements")
        if rule["exact"] is not None and total != rule["exact"]:
            return [ISSUE]
        if any(op.get(k) != rule[k] for k in ("ref", "ceiling", "limits", "placement_limit")) or op.get("constraints", []) != rule["constraints"]:
            return errors + [ISSUE]
        if total and draft.get("evidence", {}).get("terms") != rule:
            errors.append("recheck budget evidence against the original instructions")
    errors.extend(channel_cap_findings(op, draft, rule))
    errors.extend(experiment_prohibition_findings(op, draft, rule))
    if any(not rule or k not in valid or money[k] > rule["limits"].get(k, 0) for k in money):
        return sorted(set(errors + ["check approved placements, risk and caps"]))
    style = op["policy"]
    if not total:
        if style not in ("pause", "flexible") and valid and op["ceiling"] and draft["decision"] != "clarify":
            errors.append("review whether available evidence supports an investment")
        return errors
    if style == "flexible" and op["directions"]:
        bound = {row["source"] for row in (rule["constraints"] if rule else [])}
        if any("direction:" + d["ref"] not in bound for d in op["directions"]):
            errors.append("customer direction could not be independently validated")
    f = draft["evidence"]
    if (f.get("terms") or {}).get("ref") != op["ref"] or not op["ref"]:
        errors.append("missing signed ceiling source")
    for k in valid:
        row = f.get("outcomes", {}).get(k, {})
        if sorted(row.get("sources", [])) != op["sources"][k] or any(row.get(x) != v for x, v in op["counts"][k].items()):
            errors.append("recheck observations and cutoff")
    if {b["placement"] for b in draft["basis"]} != set(money) or any(
        b["sources"] != f["outcomes"][b["placement"]]["sources"] or [b["events"], b["cost_cents"]] != valid[b["placement"]]
        for b in draft["basis"]
    ):
        errors.append("recheck cited basis")
    retrieved = {d["ref"]: d for d in f.get("notes", [])}
    allowed = {
        d["ref"]: d
        for d in c.get("notes", [])
        if d["approved"] and d["market"] == c["market"] and d["client"] == c["client"] and d["known"] <= c["as_of"] <= d["expires"]
    }
    if any(d["ref"] not in retrieved for d in op["directions"]) or any(
        k not in allowed or any(allowed[k][x] != row[x] for x in ("text", "kind")) for k, row in retrieved.items()
    ):
        errors.append("retrieve current customer guidance")
    errors.extend(policy_findings(op, draft, c))
    if op["study"]:
        t = f.get("trial") or {}
        if t.get("ref") != op["study"]["ref"] or t.get("metric") != c["study"]["metric"] or [
            [a["events"], a["assigned"]] for a in t.get("arms", [])
        ] != op["study"]["arms"]:
            errors.append("verify both comparison arms")
        proposal = draft.get("proposal", {})
        if len(set(proposal.get("arms", []))) != 2 or proposal.get("metric") != op["goal"]:
            errors.append("provide a controlled follow-up")
    return sorted(set(errors))
