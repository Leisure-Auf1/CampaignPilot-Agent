"""Unified budget & policy authorization combining LLM intent with exact guardrails.

Architecture:
- Money stays exact integer cents (Decimal / Fraction / divmod):
  reserves round UP before subtraction; spend caps round DOWN.
- Deterministic guardrails handle formal constraints, Chinese/English ratios,
  independent divmod verification, and provenance/anti-abuse policy gates.
- LLM Agent open-ended NL extraction (intent_agent) handles colloquial, bilingual,
  and non-standard expressions, verified via verbatim quote grounding + quantities parser
  + fail-closed invariants before tightening any spending bound.
"""
from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import re
from typing import Any
import unicodedata

import source  # noqa: F401 - ensures package & guardrails paths are loaded
import audit
import budget as v2_budget
import quantities as v2_quantities
import tools_local
from budget import CLAUSE, Unclear
from planner import quote as v2_quote


def cents(value) -> int:
    amount = Decimal(str(value)) * 100
    if amount < 0 or amount != int(amount):
        raise ValueError("invalid currency precision")
    return int(amount)


NON_BUDGET_METRIC_RE = re.compile(
    r"\b(?:per\s+\$\d+|arm\s+minimum|(?:each|per)[ -]arm|of\s+media\s+for\s+each|"
    r"cost\s+per|price\s+per|contribution\s+is|value\s+is|frequency\s+(?:cap|limit)|"
    r"attribution\s+window|lookback\s+window|retention|conversion\s+rate|click[- ]through|"
    r"unit\s+price|retail\s+price|order\s+value|rate)\b"
    r"|(?<![A-Za-z])(?:cpa|cpc|cpm|ctr|cvr|vtr|roas|roi|aov|ltv|cac|ecpm|ecpa|arpu|rpv)(?![A-Za-z])"
    r"|频控|频次|归因窗口|客单价|单价|售价|转化率|点击率|留存率|复购率|完播率|退货率|毛利率|率|成本|费用",
    re.I,
)
SPEND_AUTHORITY_CUE_RE = re.compile(
    r"\b(?:spend|spending|spent|allocate|allocated|allocation|save|saved|reserve|reserved|retain|retained|"
    r"hold|withhold|withheld|deploy|deployed|use|commit|committed|invest|invested|fund|funds|funded|"
    r"budget|balance|wallet|outlay|cap|capped|ceiling|limit|limited|earmark|unspent|aside|leave|keep|rollout|"
    r"authorized|authorised|pause|freeze|halt|stop|zero\s+budget|"
    r"at\s+most|no\s+more\s+than|up\s+to|maximum|exceed|share|proportion|"
    r"of\s+(?:each|every)\s+dollar|nickels?|dimes?|penn(?:y|ies)|cents?)\b"
    r"|预算|资金|余额|余款|余下|剩余|动用|保留|预留|留出|留着|留下|留作|留存(?!率)|存留|存起来|花费?|支出|投放|上限|封顶|最多|至多|不超过|不超|不高于|占比|比例|冻结|暂停|停止|禁止|停投|禁投|零预算|零投放"
    r"|成(?![本交功单员品果熟立长效绩])|分之|百分之|授权",
    re.I,
)
ACTIVE_SPEND_VERB_RE = re.compile(
    r"\b(?:spend|spent|allocate|deploy|fund|reserve|retain|hold\s+back|of\s+(?:each|every)\s+dollar|"
    r"cap(?:ped)?\s+(?:spend|budget|total|each|every|\w+\s+at)|limit(?:ed)?\s+(?:spend|budget|total|each|every|\w+\s+to)|"
    r"(?:no\s+more\s+than|at\s+most|not\s+exceed)\s+(?:\$|usd\s*)?\d|"
    r"pause\s+(?:all|spend|budget|rollout)|freeze|do\s+not\s+spend|zero\s+budget)\b|"
    r"预算|余额|动用|保留|预留|留出|留着|留下|留作|封顶|冻结|暂停(?:全部|投放|支出)|停投|禁投|零预算|总上限|投放上限|(?:渠道|平台).{0,10}(?:上限|封顶|最多|不超过|不超|占比)",
    re.I,
)
EXPLICIT_CAP_CUE_RE = re.compile(
    r"\b(?:at\s+most|no\s+more\s+than|up\s+to|cap(?:ped)?|limit(?:ed)?|ceiling|maximum|max|only\s+spend|spend\s+only|do\s+not\s+exceed)\b"
    r"|最多|至多|不超过|不超|不高于|上限|封顶|只花|仅花|只投|仅投|只用|仅用|只动用|仅动用|最多动用|最多花费|最多支出",
    re.I,
)
RESERVE_SEMANTIC_CUE_RE = re.compile(
    r"\b(?:save|reserve|reserved|retain|keep|hold(?:\s+back)?|leave|aside|unspent|uncommitted|untouched|unused|"
    r"earmark|withhold|withheld|cushion|buffer|emergency|backup|spare)\b"
    r"|保留|预留|留出|留着|留下|留作|留存(?!率)|存留|存起来|扣留|暂留|备用|应急|不动|不花|"
    r"其余(?:再|正常)?投|剩余(?:再|正常)?投|剩下(?:的)?(?:再|正常)?投",
    re.I,
)
APPROX_CUE_RE = re.compile(
    r"大概|大约|左右|上下|差不多|一点点|少量|几成|三四成|两三成|多一点|试水|看着给|"
    r"\b(?:roughly|approximately|around|about|some|modest|small amount|sliver|slice|a bit|few)\b",
    re.I,
)
COLLOQUIAL_PAUSE_RE = re.compile(
    r"按兵不动|先别(?:花|投|动|烧)|别(?:花|投|烧)钱|先不(?:花|投|动)|全部留着|一分(?:钱)?(?:都)?不(?:花|投)|"
    r"冻结|暂停(?:全部|一切|所有)?(?:投放|支出|预算)?|停投|禁投|零预算|零投放|"
    r"\b(?:hold\s+fire|don['’]t\s+spend|do\s+not\s+spend|no\s+spending|freeze\s+(?:all\s+)?(?:spend|budget|ads)?|"
    r"pause\s+(?:all\s+)?(?:spend|spending|budget|rollout|ads)|sit\s+tight|keep\s+all\s+cash)\b",
    re.I,
)


def _is_budget_restatement(line: str, wallet: int) -> bool:
    norm = unicodedata.normalize("NFKC", line).replace("⁄", "/")
    money = re.findall(r"(?:\$|USD\s*)(\d+(?:,\d{3})*(?:\.\d+)?)", norm, re.I)
    share = re.search(
        r"%|\d\s*/\s*\d|成(?![本交功单员品果熟立长效绩])|分之|百分之|\b(?:half|thirds?|quarters?|fourths?|fifths?|sixths?|sevenths?|eighths?|"
        r"ninths?|tenths?|percent|fraction|portion)\b",
        norm,
        re.I,
    )
    if (
        money
        and len(money) == 1
        and Decimal(money[0].replace(",", "")) * 100 == wallet
        and not share
        and not re.search(
            r"\b(exactly|aside|save|withhold|unspent|reserve|per|only|hold|cap|max|most)\b|保留|预留|留出|留着|留下|留作|上限|最多",
            norm,
            re.I,
        )
    ):
        return True
    return False


def directions(question: str, wallet: int) -> str:
    """Filter request sentences to clauses potentially carrying spending authority,
    without choking on ordinary KPIs, time windows, frequency caps, experiment prices, or creative exclusions."""
    clauses_out: list[str] = []
    for raw in CLAUSE.split(question):
        line = raw.strip()
        if not line:
            continue
        norm = unicodedata.normalize("NFKC", line).replace("⁄", "/")

        # Strip pure no-new-experiment prohibitions so they never trigger a global spend pause.
        if v2_budget.EXPERIMENT_PROHIBITION_RE.search(norm) and not re.search(
            r"全部|所有|一切|总预算|\ball\s+(?:spend|spending|ads|budget|rollout)\b", norm, re.I
        ):
            rem_exp = v2_budget.EXPERIMENT_PROHIBITION_RE.sub(" ", norm).strip()
            if not (rem_exp and v2_budget._HAS_QTY_RE.search(rem_exp) and SPEND_AUTHORITY_CUE_RE.search(rem_exp)):
                continue
            norm = rem_exp
            line = rem_exp

        # Strip local creative exclusions while preserving any remaining budget clause in the sentence.
        if v2_budget.CREATIVE_EXCLUSION.search(norm) and not re.search(
            r"全部|所有|一切|预算|资金|余额|\ball\s+(?:spend|spending|ads|budget)", norm, re.I
        ):
            sub_parts: list[str] = []
            for p in v2_budget.clauses(norm):
                p = p.strip()
                if not p:
                    continue
                if not v2_budget.CREATIVE_EXCLUSION.search(p):
                    sub_parts.append(p)
                else:
                    rem = v2_budget.CREATIVE_EXCLUSION.sub(" ", p).strip()
                    if rem and v2_budget._HAS_QTY_RE.search(rem) and SPEND_AUTHORITY_CUE_RE.search(rem):
                        sub_parts.append(rem)
            if not sub_parts:
                continue
            norm = "; ".join(sub_parts)
            line = norm

        if re.match(
            r"^(?:count\s+(?:one|each|a|individual)\b|for\s+this\s+buy,|treat\s+an?\b|"
            r"a\s+rollout\s+success\s+is\b|for\s+the\s+booked\s+ad,\s*count\b)",
            norm,
            re.I,
        ):
            continue
        if re.search(r"(?:each|per)[ -]arm|arm minimum|per \$\d+|of media for each", norm, re.I) and not re.search(
            r"%|/|成(?![本交功单员品果熟立长效绩])|分之|百分之", norm
        ):
            continue
        if re.search(r"\bif\b.*\b(?:new|extra|additional)\s+(?:money|funds|budget)\b", norm, re.I) and not re.search(
            r"\$|USD", norm, re.I
        ):
            continue
        if re.search(
            r"\b(?:historical|previous|past|logged|observed|last\s+(?:week|month|quarter|year))\s+(?:spend|spending|cost)\b|\bspend\s+was\b",
            norm,
            re.I,
        ) and not re.search(r"%|/|成(?![本交功单员品果熟立长效绩])|分之|百分之", norm):
            continue
        if re.search(r"\b(?:another dollar|unused dollars|the dollars that|percentage-point)\b", norm, re.I) and not re.search(
            r"\$|USD", norm, re.I
        ):
            continue
        if _is_budget_restatement(norm, wallet):
            continue
        if re.search(
            r"\bper\s+(?:fulfilled\s+|confirmed\s+|qualified\s+|new\s+|eligible\s+)?"
            r"(?:order|outcome|conversion|install|click|download|lead|drive|claim|kit|booking|signup|user|customer)\b",
            norm,
            re.I,
        ) and not re.search(r"%|/|成(?![本交功单员品果熟立长效绩])|分之|百分之", norm):
            continue

        # Strip purely non-budget metric/window/frequency phrases before deciding whether a spend cue remains.
        stripped = v2_budget.NON_BUDGET_PHRASE.sub(" ", norm).strip()
        if NON_BUDGET_METRIC_RE.search(norm) and not ACTIVE_SPEND_VERB_RE.search(stripped):
            continue

        if not re.search(r"\$|USD|美元|美分|人民币|[元円%％]", norm, re.I) and re.search(
            r"(?:^|预算|投放|支出|花费)\s*上限为\s*0(?:\.0+)?$", norm
        ):
            raise Unclear("confirm USD currency and unit", "request", line)

        if SPEND_AUTHORITY_CUE_RE.search(stripped) or re.search(
            r"\$|USD|\b(?:dollars?|cents?|nickels?|dimes?|penn(?:y|ies)|euros?|EUR)\b|[£€¥]|每\s*[\d一二两三四五六七八九十百千万零]+\s*(?:美元|元)|(?:美元|美分|人民币|元)",
            stripped,
            re.I,
        ):
            clauses_out.append(line)
    return "\n".join(clauses_out)


def _quote_in_sources(quote: str, case: dict[str, Any]) -> str | None:
    """Verify an LLM-extracted quote is verbatim grounded in request or an active approved direction."""
    q_norm = unicodedata.normalize("NFKC", quote or "").strip().casefold()
    if len(q_norm) < 2:
        return None
    req_norm = unicodedata.normalize("NFKC", case["request"]["question"]).casefold()
    if q_norm in req_norm:
        return "request"
    as_of = case["request"]["as_of"]
    for d in case.get("notes", []):
        if (
            d.get("kind") == "direction"
            and d.get("approved") is True
            and d.get("known", "") <= as_of <= d.get("expires", "9999-12-31")
        ):
            d_norm = unicodedata.normalize("NFKC", d.get("text", "")).casefold()
            if q_norm in d_norm:
                return "direction:" + d["ref"]
    return None


def _number_grounded_in_quote(quote: str, value_type: str, num: int, den: int, usd_amount: str) -> bool:
    """Verify the LLM did not hallucinate a number absent from the verbatim quote,
    reusing the general quantities.py parser rather than a narrow hardcoded dict."""
    norm = unicodedata.normalize("NFKC", quote).casefold()
    tokens = v2_quantities.tokenize(quote)

    if value_type == "ratio":
        if den <= 0 or num < 0 or num > den:
            return False
        frac = Fraction(num, den)
        # 1) General quantities parser scan across tokens (handles %, a/b, English fractions, 成/成半/半成, 分之, 百分之, 半)
        i = 0
        while i < len(tokens):
            try:
                parsed = v2_quantities.quantity(tokens, i)
            except ValueError:
                parsed = None
            if parsed:
                val, unit, j = parsed
                if unit == "ratio" and val == frac:
                    return True
                i = max(i + 1, j)
            else:
                i += 1
        # 2) Explicit "a out of b" / "a in every b"
        for a, b in re.findall(r"(\d+)\s*(?:out\s+of|in\s+every|of\s+every)\s*(\d+)", norm):
            if int(b) > 0 and Fraction(int(a), int(b)) == frac:
                return True
        # 3) Colloquial half terms ("对半", "五五")
        if frac == Fraction(1, 2) and any(tok in norm for tok in ("对半", "五五", "一半")):
            return True
        # 4) Chinese "每X块/美元...花/用/留Y"
        for m in re.finditer(r"每\s*(\d+)\s*(?:美元|块|元).*?(\d+)", norm):
            a, b = int(m.group(1)), int(m.group(2))
            if a > 0 and (Fraction(b, a) == frac or Fraction(a - b, a) == frac):
                return True
        return False

    if value_type == "usd":
        try:
            target_cents = cents(usd_amount.replace("$", "").replace(",", "").strip())
        except (InvalidOperation, ValueError):
            return False
        i = 0
        while i < len(tokens):
            try:
                parsed = v2_quantities.quantity(tokens, i)
            except ValueError:
                parsed = None
            if parsed:
                val, unit, j = parsed
                if unit == "cents" and val == target_cents:
                    return True
                i = max(i + 1, j)
            else:
                i += 1
        for m in re.findall(r"(?:\$|usd\s*)(\d+(?:,\d{3})*(?:\.\d+)?)", norm, re.I):
            if cents(m.replace(",", "")) == target_cents:
                return True
        return False
    return False


def _quote_already_covered(quote: str, constraints: list[dict[str, Any]]) -> bool:
    q_norm = unicodedata.normalize("NFKC", quote).strip().casefold()
    for row in constraints:
        existing = unicodedata.normalize("NFKC", row.get("quote") or "").strip().casefold()
        if existing and (q_norm in existing or existing in q_norm):
            return True
    return False


def _integrate_llm_budget_intent(
    c: dict[str, Any],
    rule: dict[str, Any],
    case: dict[str, Any],
    intent: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Intersect verified open-NL LLM budget extraction with deterministic rule.

    Guarantees:
    - LLM can understand colloquial/mixed-language caps, reserves, pauses, and vague limits
      that formal parsing missed.
    - Deterministic verifier requires verbatim quote grounding + exact number grounding +
      integer-cent Fraction/divmod math, and NEVER allows LLM to loosen a hard cap!
    """
    audit_note: dict[str, Any] = {"llm_budget_applied": False, "llm_budget_action": "none"}
    if not intent or intent.get("source") != "local_llm_agent":
        return rule, audit_note

    kind = intent.get("budget_kind", "none")
    quote = (intent.get("verbatim_budget_quote") or "").strip()
    is_approx = bool(intent.get("is_approximate", False))

    if kind == "none" and not is_approx:
        return rule, audit_note

    src = _quote_in_sources(quote, case)
    if not src:
        audit_note["llm_budget_action"] = "ignored_ungrounded_quote"
        return rule, audit_note

    if v2_budget.CREATIVE_EXCLUSION.search(quote) and not re.search(r"全部|所有|预算|资金|余额", quote):
        audit_note["llm_budget_action"] = "ignored_creative_exclusion"
        return rule, audit_note
    if v2_budget.EXPERIMENT_PROHIBITION_RE.search(quote) and not re.search(r"全部|所有|总预算|\ball\s+(?:spend|spending|ads|budget|rollout)\b", quote, re.I):
        audit_note["llm_budget_action"] = "ignored_experiment_prohibition"
        return rule, audit_note
    if re.search(r"(?:each|per)[ -]arm|arm minimum|per \$\d+|of media for each", quote, re.I) and not re.search(
        r"%|/|成(?![本交功单员品果熟立长效绩])|分之|百分之", quote
    ):
        audit_note["llm_budget_action"] = "ignored_experiment_arm_price"
        return rule, audit_note
    stripped_q = v2_budget.NON_BUDGET_PHRASE.sub(" ", quote).strip()
    if NON_BUDGET_METRIC_RE.search(quote) and not ACTIVE_SPEND_VERB_RE.search(stripped_q):
        audit_note["llm_budget_action"] = "ignored_non_budget_kpi"
        return rule, audit_note

    # 1) Approximate / unclear spending limit -> fail-closed Unclear!
    if kind == "unclear" or is_approx:
        if APPROX_CUE_RE.search(quote) or (kind == "unclear" and SPEND_AUTHORITY_CUE_RE.search(stripped_q)):
            if SPEND_AUTHORITY_CUE_RE.search(stripped_q) or APPROX_CUE_RE.search(quote):
                raise Unclear("agent flagged approximate or unclear spending instruction", src, quote)
        return rule, audit_note

    # 2) Colloquial pause / freeze (e.g., "这周先按兵不动，别花钱")
    if kind == "pause":
        if COLLOQUIAL_PAUSE_RE.search(quote) and not re.search(r"不要暂停|不禁止|do not pause|\bif\b|如果", quote, re.I):
            already_paused = any(
                r.get("operation") == "pause" and r.get("scope") == "total" and r.get("active")
                for r in rule["constraints"]
            )
            if not already_paused:
                new_rule = dict(rule)
                new_rule["ceiling"] = 0
                new_rule["constraints"] = list(rule["constraints"]) + [
                    {
                        "operation": "pause",
                        "unit": "cents",
                        "numerator": 0,
                        "denominator": 1,
                        "basis": "absolute",
                        "scope": "total",
                        "placement": None,
                        "source": src,
                        "quote": quote,
                        "effective": None,
                        "expires": None,
                        "active": True,
                        "base_cents": None,
                        "cap_cents": 0,
                        "extracted_by": "intent_agent_verified",
                    }
                ]
                audit_note = {"llm_budget_applied": True, "llm_budget_action": "enforced_colloquial_pause", "quote": quote}
                return new_rule, audit_note
        return rule, audit_note

    # 3) Colloquial exact cap or reserve not already captured in deterministic constraints,
    #    OR LLM-verified reserve direction correcting a default deterministic cap on the same quote.
    covered_idxs = [
        idx
        for idx, row in enumerate(rule["constraints"])
        if (row.get("quote") or "").strip()
        and (
            unicodedata.normalize("NFKC", quote).strip().casefold()
            in unicodedata.normalize("NFKC", row.get("quote") or "").strip().casefold()
            or unicodedata.normalize("NFKC", row.get("quote") or "").strip().casefold()
            in unicodedata.normalize("NFKC", quote).strip().casefold()
        )
    ]
    can_override_default_cap = (
        kind == "reserve"
        and len(covered_idxs) == 1
        and rule["constraints"][covered_idxs[0]].get("operation") == "cap"
        and rule["constraints"][covered_idxs[0]].get("scope") == "total"
        and not EXPLICIT_CAP_CUE_RE.search(rule["constraints"][covered_idxs[0]].get("quote") or "")
        and not EXPLICIT_CAP_CUE_RE.search(quote)
        and bool(
            RESERVE_SEMANTIC_CUE_RE.search(quote)
            or RESERVE_SEMANTIC_CUE_RE.search(rule["constraints"][covered_idxs[0]].get("quote") or "")
        )
    )
    if kind in ("cap", "reserve") and (not covered_idxs or can_override_default_cap):
        vtype = intent.get("budget_value_type", "none")
        num = int(intent.get("ratio_numerator", 0))
        den = int(intent.get("ratio_denominator", 1))
        usd = (intent.get("usd_amount") or "").strip()
        if not _number_grounded_in_quote(quote, vtype, num, den, usd):
            audit_note["llm_budget_action"] = "rejected_ungrounded_number"
            return rule, audit_note

        remaining_constraints = [
            r for idx, r in enumerate(rule["constraints"]) if not (can_override_default_cap and idx == covered_idxs[0])
        ]
        if kind == "reserve" and any(r.get("active") and r.get("operation") == "reserve" for r in remaining_constraints):
            raise Unclear("confirm the combined amount to reserve", src, quote)

        wallet = c["wallet"]
        signed = c["ledger"][-1]["total"]
        available = min(wallet, signed)
        base_name = intent.get("budget_base", "implicit")
        if vtype == "usd":
            base_name = "absolute"
            n_val, d_val, unit = cents(usd.replace("$", "").replace(",", "").strip()), 1, "cents"
        else:
            unit = "ratio"
            frac = Fraction(num, den)
            n_val, d_val = frac.numerator, frac.denominator
            q_low = quote.casefold()
            if "余额" in quote or any(w in q_low for w in ("wallet", "balance", "remaining", "left")):
                base_name = "wallet"
            elif "总预算" in quote or any(w in q_low for w in ("total budget", "budget", "ledger")):
                base_name = "ledger"
            elif "available" in q_low:
                base_name = "available"
            elif base_name in ("none", "implicit"):
                base_name = "implicit"

        if base_name == "implicit":
            if wallet != signed:
                raise Unclear("specify the reference amount", src, quote)
            base_name = "wallet"

        bases = {"wallet": wallet, "ledger": signed, "available": available, "absolute": 1}
        base_cents = bases[base_name]
        # Exact divmod arithmetic: reserve rounds UP before subtraction; cap rounds DOWN.
        raw_n = n_val * (base_cents if unit == "ratio" else 1)
        whole, rem = divmod(raw_n, d_val)
        cap_cents = base_cents - whole - bool(rem) if kind == "reserve" else whole
        if cap_cents < 0:
            raise Unclear("reserve exceeds balance", src, quote)

        chan_scope, chan_targets = v2_budget.match_channel_scope(quote, c.get("option_channels"))
        if kind == "cap" and chan_scope in ("channel", "each_channel", "each_platform"):
            eff_scope = chan_scope
            eff_channel = (chan_targets[0] if len(chan_targets) == 1 else ",".join(chan_targets)) if chan_scope == "channel" else None
        else:
            eff_scope = "total"
            eff_channel = None

        new_constraint = {
            "operation": kind,
            "unit": unit,
            "numerator": n_val,
            "denominator": d_val,
            "basis": base_name,
            "scope": eff_scope,
            "placement": None,
            "source": src,
            "quote": quote,
            "effective": None,
            "expires": None,
            "active": True,
            "base_cents": None if base_name == "absolute" else base_cents,
            "cap_cents": cap_cents,
            "extracted_by": "intent_agent_reserve_override" if can_override_default_cap else "intent_agent_verified",
        }
        if eff_channel is not None:
            new_constraint["channel"] = eff_channel
        new_rule = dict(rule)
        new_rule["limits"] = dict(rule["limits"])
        new_rule["channel_limits"] = dict(rule.get("channel_limits") or {})
        new_constraints = remaining_constraints + [new_constraint]
        new_rule["constraints"] = new_constraints
        if eff_scope in ("channel", "each_channel", "each_platform"):
            v2_budget.apply_channel_constraints(
                new_rule["limits"],
                new_rule["channel_limits"],
                c.get("option_channels") or {},
                new_constraint,
                cap_cents,
            )
        elif can_override_default_cap:
            # Recompute ceiling bounded by ledger/wallet hard cap and all active total constraints.
            total_caps = [available] + [
                r["cap_cents"]
                for r in new_constraints
                if r.get("active") and r.get("scope") == "total" and r.get("cap_cents") is not None
            ]
            new_rule["ceiling"] = min(total_caps)
        else:
            new_rule["ceiling"] = min(rule["ceiling"], cap_cents)
        audit_note = {
            "llm_budget_applied": True,
            "llm_budget_action": "overrode_default_cap_with_verified_reserve" if can_override_default_cap else f"enforced_colloquial_{kind}",
            "cap_cents": cap_cents,
            "quote": quote,
        }
        return new_rule, audit_note

    return rule, audit_note


def adapt(case: dict[str, Any], options: list[dict[str, Any]]) -> dict[str, Any]:
    """Translate SQLite case snapshot + settled metrics into exact integer-cent ledger."""
    q = case["request"]
    wallet = cents(q["budget_usd"])
    m_total = re.search(r"Total budget\*\*\s*USD\s*([\d,]+(?:\.\d+)?)", case["brief"])
    ceiling = cents(m_total[1].replace(",", "")) if m_total else wallet
    floor = q["secondary_operator"] == ">="
    limit = Decimal(str(q["secondary_limit_pct"]))
    risk = 100 - limit if floor else limit

    limits: dict[str, int] = {}
    option_channels: dict[str, dict[str, str]] = {}
    ledger_rows: list[dict[str, Any]] = []
    for o in options:
        r = o["row"]
        d = r["delivery"]
        sc = r.get("scope") or {}
        name = d["delivery_id"]
        limits[name] = cents(o["limit"]) if r["eligible"] and not o.get("blocked") else 0
        option_channels[name] = {
            "channel": str(sc.get("channel") or "").strip(),
            "platform": str(sc.get("platform") or "").strip(),
            "scope_id": str(sc.get("scope_id") or "").strip(),
        }
        if r["outcome_status"] != "confirmed" or r["secondary_status"] != "confirmed":
            continue
        y, g = r["outcome"], r["secondary"]
        ledger_rows.append(
            dict(
                option=name,
                market=q["case_id"],
                status="closed",
                events=y["count"],
                ref=name,
                known=max(d["delivery_date"], y["reported_on"], g["reported_on"]),
                cents=cents(d["spend_usd"]),
                reviewed=g["denominator"],
                returns=g["denominator"] - g["numerator"] if floor else g["numerator"],
            )
        )

    day = q["as_of"]
    rule = dict(
        ref=q["case_id"],
        market=q["case_id"],
        effective=day,
        reported=day,
        total=ceiling,
        limits=limits,
        max_return_pct=float(risk),
    )
    notes = []
    for d in case.get("notes", []):
        notes.append(
            dict(
                ref=d["ref"],
                kind=d.get("kind", "direction"),
                approved=d.get("approved", False),
                client=d.get("client", q["campaign_id"]),
                market=d.get("market", q["case_id"]),
                known=d.get("known", day),
                expires=d.get("expires", day),
                text=d["text"],
            )
        )
    return dict(
        wallet=wallet,
        client=q["campaign_id"],
        market=q["case_id"],
        as_of=day,
        options=list(limits),
        option_channels=option_channels,
        ledger_rows=ledger_rows,
        ledger=[rule],
        notes=notes,
        request=directions(q["question"], wallet),
        raw_request=q["question"],
        metrics={"events": [q["success_event"]]},
    )


def build_authorization_opinion(
    c: dict[str, Any],
    case: dict[str, Any],
    intent: dict[str, Any] | None = None,
    *,
    v2_model: Any = None,
    run_llm_coverage: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build independent authorization & policy opinion using guardrails + verified LLM intent."""
    rule = audit.authorization(c, model=v2_model if run_llm_coverage else None)
    if not rule:
        raise ValueError("missing authority")

    if rule.get("status") == "clarify":
        return rule, {"unclear": rule["budget_issue"], "question": rule["question"]}
    rule, llm_budget_audit = _integrate_llm_budget_intent(c, rule, case, intent)

    snap = c["as_of"]
    active_directions = [
        d
        for d in c.get("notes", [])
        if d["kind"] == "direction"
        and d["approved"] is True
        and d["market"] == c["market"]
        and d["client"] == c["client"]
        and d["known"] <= snap <= d["expires"]
    ]

    predicted_policy = (intent or {}).get("allocation_policy", "flexible")
    if predicted_policy not in ("efficiency", "safety", "even", "pause", "flexible"):
        predicted_policy = "flexible"

    style = predicted_policy
    evidence = audit.policy_evidence(c, style) if style in ("safety", "even", "efficiency") else None

    # Universal LLM + deterministic provenance bridge for open-NL 'safety' and 'even' policies.
    if style in ("safety", "even") and evidence is None and intent and intent.get("source") == "local_llm_agent":
        pq = (intent.get("policy_quote") or "").strip()
        if pq and len(pq) >= 4:
            if style == "safety":
                for d in active_directions:
                    if audit.is_valid_policy_quote(d["text"], pq, "safety"):
                        evidence = {"source": "direction:" + d["ref"], "quote": pq}
                        break
            elif style == "even" and not rule.get("placement_limit"):
                for d in active_directions:
                    if audit.is_valid_policy_quote(d["text"], pq, "even"):
                        evidence = {"source": "direction:" + d["ref"], "quote": pq}
                        break
                if evidence is None and audit.is_valid_policy_quote(case["request"]["question"], pq, "even"):
                    evidence = {"source": "request", "quote": pq}

    policy_audit = {
        "model_policy": predicted_policy,
        "resolved_policy": style,
        "downgraded": False,
        "reason": None,
    }

    if any(row["operation"] == "pause" and row["scope"] == "total" and row["active"] for row in rule["constraints"]):
        style = "pause"
        evidence = next(
            dict(source=r["source"], quote=r["quote"])
            for r in rule["constraints"]
            if r["operation"] == "pause" and r["scope"] == "total" and r["active"]
        )
        policy_audit = {
            "model_policy": predicted_policy,
            "resolved_policy": "pause",
            "downgraded": predicted_policy != "pause",
            "reason": None if predicted_policy == "pause" else "explicit zero-spend or pause constraint overrides policy",
        }
    elif style in ("safety", "even") and not evidence:
        eff_ev = audit.policy_evidence(c, "efficiency")
        style = "efficiency" if eff_ev else "flexible"
        evidence = eff_ev
        policy_audit = {
            "model_policy": predicted_policy,
            "resolved_policy": style,
            "downgraded": True,
            "reason": f"downgraded from {predicted_policy} to {style}: missing explicit {predicted_policy} quote in authorized sources",
        }
    elif style == "pause" and rule["ceiling"] > 0:
        eff_ev = audit.policy_evidence(c, "efficiency")
        style = "efficiency" if eff_ev else "flexible"
        evidence = eff_ev
        policy_audit = {
            "model_policy": predicted_policy,
            "resolved_policy": style,
            "downgraded": True,
            "reason": "downgraded from pause: no verified zero-spend constraint",
        }
    elif style == "efficiency" and not evidence:
        style = "flexible"
        policy_audit["resolved_policy"] = "flexible"

    no_exp_c, no_exp_q_c = v2_budget.prohibits_new_experiments(c)
    no_exp_case, no_exp_q_case = v2_budget.prohibits_new_experiments(case) if case else (False, None)
    no_new_experiments = bool(rule.get("no_new_experiments") or no_exp_c or no_exp_case)
    no_new_experiments_quote = rule.get("no_new_experiments_quote") or no_exp_q_c or no_exp_q_case

    op = dict(
        rule,
        goal="events",
        readiness={"clarify": False},
        directions=active_directions,
        study=None,
        policy=style,
        model_policy=predicted_policy,
        policy_evidence=evidence,
        policy_audit=policy_audit,
        no_new_experiments=no_new_experiments,
        no_new_experiments_quote=no_new_experiments_quote,
        eligible={},
        risks={},
        counts={},
        sources={},
    )
    for x in c["ledger_rows"]:
        k = x["option"]
        if (
            x["market"] == c["market"]
            and x["known"] <= c["as_of"]
            and x["status"] == "closed"
            and x["events"]
            and x["cents"]
            and rule["limits"].get(k, 0)
            and x["reviewed"]
            and 100 * x["returns"] <= Decimal(str(rule["max_return_pct"])) * x["reviewed"]
        ):
            op["eligible"][k] = [x["events"], x["cents"]]
            op["risks"][k] = [x["returns"], x["reviewed"]]
            op["counts"][k] = {key: x[key] for key in ("events", "cents", "returns", "reviewed")}
            op["sources"][k] = [x["ref"]]

    return op, llm_budget_audit


def compute_allocation_from_agent_choice(
    c: dict[str, Any],
    op: dict[str, Any],
    options: list[dict[str, Any]],
    agent_choice: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic integer-cent allocation tool executing the LLM Agent's chosen strategy & order."""
    rule = {
        "ref": op["ref"],
        "max_return_pct": op["max_return_pct"],
        "ceiling": op["ceiling"],
        "limits": dict(op["limits"]),
        "channel_limits": dict(op.get("channel_limits") or {}),
        "channel_groups": dict(op.get("channel_groups") or {}),
        "constraints": list(op["constraints"]),
        "exact": op["exact"],
        "placement_limit": op["placement_limit"],
    }
    outcomes = tools_local.results(c)
    facts: dict[str, Any] = {
        "terms": rule,
        "outcomes": outcomes,
        "notes": [{k: d[k] for k in ("ref", "kind", "text")} for d in op.get("directions", [])],
    }
    allowed = tools_local.assess(dict(facts=facts, goal="events", case=c))

    by_id = {o["metric"]["delivery_id"]: o for o in options}
    decision = agent_choice.get("decision", "fund")
    strategy = agent_choice.get("strategy", "rank_fill")
    focus_id = (agent_choice.get("focus_delivery_id") or "").strip()

    if strategy == "safety_priority":
        def _risk_key(o):
            k = o["metric"]["delivery_id"]
            rk = op.get("risks", {}).get(k)
            rate = Fraction(rk[0], rk[1]) if rk and rk[1] else Fraction(1, 1)
            return (rate, -o["score"])
        full_order = [o["metric"]["delivery_id"] for o in sorted(options, key=_risk_key)]
    elif strategy == "focus_single" and focus_id in by_id:
        full_order = [focus_id]
    else:
        full_order = [o["metric"]["delivery_id"] for o in sorted(options, key=lambda x: -x["score"])]

    chan_limits = rule["channel_limits"]
    chan_groups = rule["channel_groups"]

    def _channel_room(delivery_id: str, chan_used: Counter) -> int | None:
        rooms = [
            max(0, chan_limits[g] - chan_used[g])
            for g in chan_groups.get(delivery_id, [])
            if g in chan_limits
        ]
        return min(rooms) if rooms else None

    funds: dict[str, int] = {}
    if decision == "fund" and strategy != "hold" and rule["ceiling"] > 0:
        if strategy == "even_split" and not rule["placement_limit"]:
            pool = [k for k in full_order if k in allowed and not by_id[k]["issues"]]
            if pool:
                sub_allowed = {k: allowed[k] for k in pool}
                raw_even = v2_quote(rule, {"strategy": "even", "lead": pool[0]}, sub_allowed)
                used = Counter()
                chan_used = Counter()
                booked = set()
                for k in pool:
                    o = by_id[k]
                    r = o["row"]
                    sid, ad_id = r["scope"]["scope_id"], r["ad"]["ad_id"]
                    if (sid, ad_id) in booked:
                        continue
                    amt = raw_even.get(k, 0)
                    scope_cap = r["scope"]["max_spend_usd"]
                    if scope_cap is not None:
                        amt = min(amt, max(0, cents(scope_cap) - used[sid]))
                    c_room = _channel_room(k, chan_used)
                    if c_room is not None:
                        amt = min(amt, c_room)
                    if amt <= 0 or (o["block"] and amt != cents(o["limit"])):
                        continue
                    funds[k] = amt
                    used[sid] += amt
                    for g in chan_groups.get(k, []):
                        chan_used[g] += amt
                    booked.add((sid, ad_id))
        else:
            left = rule["ceiling"]
            used = Counter()
            chan_used = Counter()
            booked = set()
            for k in full_order:
                o = by_id[k]
                r = o["row"]
                sid, ad_id = r["scope"]["scope_id"], r["ad"]["ad_id"]
                if k not in allowed or o["issues"] or (sid, ad_id) in booked:
                    continue
                scope_cap = r["scope"]["max_spend_usd"]
                room = left if scope_cap is None else min(left, max(0, cents(scope_cap) - used[sid]))
                c_room = _channel_room(k, chan_used)
                if c_room is not None:
                    room = min(room, c_room)
                if room <= 0:
                    continue
                amount = v2_quote(dict(rule, ceiling=room), dict(strategy="focus", lead=k), allowed).get(k, 0)
                if amount <= 0 or (o["block"] and amount != cents(o["limit"])):
                    continue
                funds[k] = amount
                left -= amount
                used[sid] += amount
                for g in chan_groups.get(k, []):
                    chan_used[g] += amount
                booked.add((sid, ad_id))
                if not left or rule["placement_limit"] or strategy == "focus_single":
                    break

    basis = [
        dict(
            placement=k,
            events=outcomes[k]["events"],
            cost_cents=outcomes[k]["cents"],
            sources=outcomes[k]["sources"],
        )
        for k in funds
    ]
    cited = list(agent_choice.get("cited_direction_refs", []))
    return dict(
        goal="events",
        funds=funds,
        remaining=c["wallet"] - sum(funds.values()),
        decision="candidate" if funds else ("clarify" if decision == "clarify" else "hold"),
        evidence=facts,
        basis=basis,
        allowed=allowed,
        choice={
            "strategy": strategy,
            "focus_delivery_id": focus_id,
            "guidance": cited,
            "summary": agent_choice.get("decision_summary", ""),
        },
    )


def independent_compare(
    c: dict[str, Any],
    op: dict[str, Any],
    draft: dict[str, Any],
    options: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Independent hard-constraint verifier (never allows loosening deterministic caps)."""
    if "budget_issue" in op or "budget_issue" in draft.get("evidence", {}):
        return [v2_budget.ISSUE]
    try:
        base_rule = audit.authorization(c)
    except Unclear:
        return [v2_budget.ISSUE]
    if not base_rule or base_rule.get("status") == "clarify":
        return [v2_budget.ISSUE]

    effective_base_ceiling = base_rule["ceiling"]
    reserve_overrides = [
        r for r in op.get("constraints", []) if r.get("extracted_by") == "intent_agent_reserve_override" and r.get("active")
    ]
    if reserve_overrides:
        wallet_hard = c["wallet"]
        ledger_hard = c["ledger"][-1]["total"]
        available_hard = min(wallet_hard, ledger_hard)
        bases_hard = {"wallet": wallet_hard, "ledger": ledger_hard, "available": available_hard, "absolute": 1}
        recomputed_caps = [available_hard]
        for brow in base_rule["constraints"]:
            if not brow.get("active") or brow.get("scope") != "total":
                continue
            bq_norm = unicodedata.normalize("NFKC", brow.get("quote") or "").strip().casefold()
            matched_ov = next(
                (
                    ov
                    for ov in reserve_overrides
                    if bq_norm
                    and (
                        unicodedata.normalize("NFKC", ov.get("quote") or "").strip().casefold() in bq_norm
                        or bq_norm in unicodedata.normalize("NFKC", ov.get("quote") or "").strip().casefold()
                    )
                ),
                None,
            )
            if (
                matched_ov is not None
                and brow.get("operation") == "cap"
                and not EXPLICIT_CAP_CUE_RE.search(brow.get("quote") or "")
                and not EXPLICIT_CAP_CUE_RE.search(matched_ov.get("quote") or "")
                and (
                    RESERVE_SEMANTIC_CUE_RE.search(matched_ov.get("quote") or "")
                    or RESERVE_SEMANTIC_CUE_RE.search(brow.get("quote") or "")
                )
            ):
                b_cents = bases_hard.get(matched_ov.get("basis", "wallet"), available_hard)
                raw_n = matched_ov["numerator"] * (b_cents if matched_ov["unit"] == "ratio" else 1)
                whole, rem = divmod(raw_n, matched_ov["denominator"])
                recomputed_caps.append(b_cents - whole - bool(rem))
            elif brow.get("cap_cents") is not None:
                recomputed_caps.append(brow["cap_cents"])
        effective_base_ceiling = min(recomputed_caps)

    if op["ceiling"] > effective_base_ceiling:
        return ["combined authorization or balance violated"]
    for k, lim in op["limits"].items():
        if lim > base_rule["limits"].get(k, 0):
            return ["check approved placements, risk and caps"]

    if op["readiness"]["clarify"] or len(op["directions"]) > 1:
        return ["no clear priority established"]
    if op["goal"] == "unclear" or draft["goal"] != op["goal"]:
        return ["reconsider the requested objective"]

    money = draft.get("funds")
    if not isinstance(money, dict) or any(type(v) != int or v <= 0 for v in money.values()):
        return ["invalid amount"]

    total = sum(money.values())
    valid = op["eligible"]
    errors: list[str] = []

    if (
        total > op["ceiling"]
        or total > effective_base_ceiling
        or type(draft.get("remaining")) is not int
        or draft["remaining"] != c["wallet"] - total
    ):
        errors.append("combined authorization or balance violated")
    if op["placement_limit"] and len(money) > op["placement_limit"]["maximum"]:
        errors.append("too many funded placements")
    if op["exact"] is not None and total != op["exact"]:
        return [v2_budget.ISSUE]
    errors.extend(audit.channel_cap_findings(op, draft, base_rule))
    errors.extend(audit.experiment_prohibition_findings(op, draft, base_rule))
    if any(k not in valid or money[k] > op["limits"].get(k, 0) or money[k] > base_rule["limits"].get(k, 0) for k in money):
        return sorted(set(errors + ["check approved placements, risk and caps"]))

    style = op["policy"]
    if not total:
        if style not in ("pause", "flexible") and valid and op["ceiling"] and draft["decision"] != "clarify":
            errors.append("review whether available evidence supports an investment")
        return errors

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

    if options is not None:
        by_id = {o["metric"]["delivery_id"]: o for o in options}
        scope_used = Counter()
        booked_pairs = set()
        for k, amt in money.items():
            if k in by_id:
                r = by_id[k]["row"]
                scope_used[r["scope"]["scope_id"]] += amt
                booked_pairs.add((r["scope"]["scope_id"], r["ad"]["ad_id"]))
        op_no_yield = dict(op)
        eff_limits = dict(op["limits"])
        eff_valid = dict(op["eligible"])
        for k in list(eff_valid):
            if k in money or k not in by_id:
                continue
            o = by_id[k]
            r = o["row"]
            sid, aid = r["scope"]["scope_id"], r["ad"]["ad_id"]
            if o["issues"] or (sid, aid) in booked_pairs or (o["block"] and cents(o["limit"]) > op["ceiling"]):
                eff_limits[k] = 0
                eff_valid.pop(k, None)
        if style not in ("pause", "even"):
            risk = {k: Fraction(*v) for k, v in op["risks"].items()} if style == "safety" else {}
            chan_limits = op.get("channel_limits") or {}
            chan_groups = op.get("channel_groups") or {}
            chan_used = Counter()
            for k, amt in money.items():
                for g in chan_groups.get(k, []):
                    chan_used[g] += amt
            for pick in money:
                if pick not in by_id:
                    continue
                pick_sid = by_id[pick]["row"]["scope"]["scope_id"]
                for other in list(eff_valid):
                    if other == pick or money.get(other, 0) >= eff_limits.get(other, 0):
                        continue
                    if any(g in chan_limits and chan_used[g] >= chan_limits[g] for g in chan_groups.get(other, [])):
                        continue
                    o_other = by_id[other]
                    other_sid = o_other["row"]["scope"]["scope_id"]
                    scope_cap = o_other["row"]["scope"]["max_spend_usd"]
                    if other_sid != pick_sid and scope_cap is not None and scope_used[other_sid] >= cents(scope_cap):
                        continue
                    if style == "safety":
                        if pick not in risk or other not in risk:
                            errors.append("missing return risk evidence")
                        elif risk[pick] > risk[other]:
                            errors.append("recheck the requested tradeoff using rates")
                    if by_id[pick]["score"] < o_other["score"] and (style != "safety" or risk.get(pick, 1) >= risk.get(other, 0)):
                        errors.append("primary yield loss requires verified guidance and lower returns")
            op_no_yield["eligible"] = {k: op["eligible"][k] for k in money if k in op["eligible"]}
            errors.extend(audit.policy_findings(op_no_yield, draft, c))
        else:
            op_no_yield["limits"] = eff_limits
            op_no_yield["eligible"] = eff_valid
            errors.extend(audit.policy_findings(op_no_yield, draft, c))
    else:
        errors.extend(audit.policy_findings(op, draft, c))
    return sorted(set(errors))
