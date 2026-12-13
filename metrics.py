"""Delivery-level metric calculation using exact Decimal arithmetic."""
from decimal import Decimal


def measure(q, r, contribution=None):
    objective = q["objective"]
    spend = Decimal(str(r["delivery"]["spend_usd"]))
    state = r["outcome_status"]
    n = r["outcome"]["count"] if r["outcome"] else None
    value = None
    if state == "confirmed":
        if objective == "cost_per_outcome":
            if n:
                value = spend / n
            else:
                state = "unavailable"
        elif objective == "net_value":
            raw_ov = str(q.get("outcome_value_usd") or "").strip()
            if contribution is None and raw_ov:
                raw_ic = str(q.get("incentive_cost_usd") or "").strip() or "0"
                contribution = Decimal(raw_ov) - Decimal(raw_ic)
            if contribution is None:
                state = "unavailable"
            else:
                value = Decimal(str(contribution)) * n - spend
        elif objective == "max_confirmed_outcomes":
            value = n
        else:
            raise ValueError(objective)
    guard = r["secondary"]
    limit = Decimal(q["secondary_limit_pct"])
    op = q["secondary_operator"]
    rate = passed = None
    if r["secondary_status"] == "confirmed":
        rate = Decimal(100) * guard["numerator"] / guard["denominator"]
        passed = {"<=": rate <= limit, ">=": rate >= limit}[op]
    return dict(
        ad_variant_id=r["ad"]["ad_id"],
        scope=dict(scope_id=r["scope"]["scope_id"]),
        spend_usd=float(spend),
        qualifying_outcomes=n,
        primary=dict(
            name=objective,
            status=state,
            unit="count" if objective == "max_confirmed_outcomes" else "USD",
            value=float(value) if value is not None else None,
        ),
        secondary=dict(
            name=q["secondary_metric"],
            status=r["secondary_status"],
            unit="percent",
            operator=op,
            limit=float(limit),
            meets_limit=passed,
            value=float(rate) if rate is not None else None,
        ),
    )
