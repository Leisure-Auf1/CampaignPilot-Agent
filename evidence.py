"""Read-only, case-scoped retrieval with strict as_of cutoff enforcement."""
import re


def visible(rows, cutoff):
    return sorted((r for r in rows if r["reported_on"] <= cutoff), key=lambda r: r["reported_on"])


def snapshot(rows, field, value):
    matches = [r for r in rows if r[field] == value]
    return matches[-1] if matches else None


def status(report, cutoff, field):
    if not report:
        return "unavailable"
    if report[field] is None:
        return "pending"
    if (report["settles_on"] or "") > cutoff:
        return "partial_window"
    if report.get("denominator", 1) in (0, None):
        return "unavailable"
    return "confirmed"


class Catalog:
    """Base case-scoped evidence assembler (subclassed by source.Sample)."""

    def retrieve(self, q):
        cutoff = q["as_of"]
        scopes = self.scopes[q["case_id"]]
        records = []
        for scope in scopes:
            sid = scope["scope_id"]
            limits = [r for r in visible(self.limits[sid], cutoff) if r["effective_on"] <= cutoff]
            for delivery in self.deliveries[sid]:
                if delivery["delivery_date"] > cutoff:
                    continue
                (ad,) = self.ads[delivery["ad_id"]]
                history = {
                    name: visible(rows[delivery["delivery_id"]], cutoff)
                    for name, rows in self.reports.items()
                }
                final = [r for r in history["outcome_reports"] if r["stage"] == "outcome"]
                if "signed seven-day reconciliation" in q["question"].lower():
                    final = [
                        r for r in final
                        if "signed seven-day" in (r["measurement_definition"] or "").lower()
                    ]
                outcome = snapshot(final, "event", q["success_event"])
                guard = snapshot(history["secondary_reports"], "metric", q["secondary_metric"])
                own = ad["ad_source"] == "campaign" and ad["campaign_id"] == q["campaign_id"]
                records.append(
                    dict(
                        delivery=delivery,
                        scope=scope,
                        ad=ad,
                        history=history,
                        eligible=bool(scope["eligible"] and own),
                        limits=[r for r in limits if r["ad_id"] == ad["ad_id"]],
                        outcome=outcome,
                        secondary=guard,
                        outcome_status=status(outcome, cutoff, "count"),
                        secondary_status=status(guard, cutoff, "numerator"),
                    )
                )
        peers = []
        requested = set(re.findall(r"\bdelivery_\d+\b", q["question"]))
        for scope in self.scopes.get(None, []):
            for d in self.deliveries[scope["scope_id"]]:
                (ad,) = self.ads[d["ad_id"]]
                if (
                    ad["ad_source"] == "peer"
                    and ad["campaign_id"] == q["campaign_id"]
                    and d["delivery_date"] <= cutoff
                    and d["delivery_id"] in requested
                ):
                    peers.append(
                        dict(
                            ad=ad,
                            delivery=d,
                            scope=scope,
                            history={k: visible(v[d["delivery_id"]], cutoff) for k, v in self.reports.items()},
                        )
                    )
        inspirations = [
            ads[0]
            for ads in self.ads.values()
            if ads[0]["ad_source"] == "peer"
            and ads[0]["campaign_id"] == q["campaign_id"]
            and ads[0]["brand"] in q["question"]
        ]
        return dict(
            request=q,
            brief=self.briefs[q["campaign_id"]],
            scopes=scopes,
            records=records,
            peers=peers,
            inspirations=inspirations,
        )
