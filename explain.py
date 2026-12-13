"""Deterministic quantitative counterfactual anchor facts (zero hallucination)."""
from collections import defaultdict
import re


def explain(q, options, picks, left):
    question = q["question"].lower()
    notes = []
    funded = [o["metric"] for o in picks]
    allrows = [o["metric"] for o in options]
    regions = defaultdict(list)
    for m in allrows:
        if m["eligible"]:
            regions[m["region"]].append(m)

    def label(m):
        return f"{m['region']} {m['ad_variant_id']} ({m['delivery_id']})"

    def observed(m):
        z = m["secondary"]
        return f"{label(m)} had {m['qualifying_outcomes']} outcomes, {z.get('numerator')}/{z.get('denominator')} reviewed, pass={z['meets_limit']}."

    if re.search(r"archive|audience|overseas|city name|histor", question):
        closed = [m for m in allrows if not m["eligible"] and m["qualifying_outcomes"] is not None]
        if closed:
            top = max(x["qualifying_outcomes"] for x in closed)
            for m in closed:
                if m["qualifying_outcomes"] == top and (m["region"].lower() in question or "archive" in question):
                    notes.append(f"{label(m)} reached {top} in {m['audience']}, but scope {m['scope']['scope_id']} is ineligible.")

    for region, group in regions.items():
        if all(m["placement_cap_usd"] == 0 for m in group):
            if float(q["budget_usd"]):
                notes.append(f"{region} has no remaining room.")
            continue
        chosen = next((m for m in funded if m["region"] == region), None)
        known = [m for m in group if m["secondary"]["status"] == "confirmed" and m["qualifying_outcomes"] is not None]
        if known and re.search(r"largest|most |leader|volume|cancellations|kickoff|what blocks|mature|cheaper", question):
            leader = max(known, key=lambda m: m["qualifying_outcomes"])
            if leader not in funded:
                notes.append(observed(leader))
        if "installs" in question and "leader" in question:
            pairs = [(x["count"], m) for m in group for x in m["upstream"] if "install" in x["event"] and x["count"]]
            if pairs:
                installs, m = max(pairs, key=lambda t: t[0])
                notes.append(
                    f"{label(m)} led with {installs} installs but has {m['qualifying_outcomes']} outcomes, "
                    f"USD {m['spend_usd']:g} spent, secondary {m['secondary']['status']}."
                )
        if re.search(r"pending|tomorrow|unfinished|blank|what blocks", question):
            pending = [m for m in group if m["secondary"]["status"] == "pending" and m["primary"]["value"] is not None]
            if pending:
                m = min(pending, key=lambda m: m["primary"]["value"])
                date = m["secondary"]["settles_on"]
                due = "after deadline" if date and date > q["decision_deadline"] else "recheck when published"
                phrase = ""
                if chosen and q["objective"] == "cost_per_outcome":
                    cheaper = m["primary"]["value"] < chosen["primary"]["value"]
                    phrase = f" USD {m['primary']['value']:.2f} per outcome would be {'cheaper' if cheaper else 'no cheaper'} if cleared."
                notes.append(f"{label(m)} lacks a settled secondary count. Due {date}, {due}.{phrase}")

    for m in funded:
        z = m["secondary"]
        name = label(m)
        if "stress" in question or "second substitution" in question or "failed review" in question:
            if "one_more_adverse_pct" in z:
                notes.append(f"{name} with one more adverse review at fixed size: {z['one_more_adverse_pct']:.2f}%, pass={z['one_more_passes']}.")
        if "late orders" in question and "maximum_adverse" in z:
            notes.append(f"{name} permits at most {z['maximum_adverse']} late orders in {z['denominator']}.")
        if "percentage-point" in question and "cushion_pp" in z:
            if "cushion" in question:
                notes.append(f"{name} has {z['cushion_pp']:.2f} percentage points of headroom.")
            else:
                top = max((x for x in regions[m["region"]] if x["secondary"]["status"] == "confirmed"), key=lambda x: x["qualifying_outcomes"] or 0)
                if top["secondary"]["cushion_pp"] < 0:
                    notes.append(f"{label(top)} misses by {-top['secondary']['cushion_pp']:.2f} percentage points.")
        if "attendance rate" in question and "complement_pct" in z:
            notes.append(f"{name} attendance {z['denominator']-z['numerator']}/{z['denominator']} = {z['complement_pct']:.2f}%.")
        if "per $100" in question and "outcomes_per_100_usd" in m:
            notes.append(f"{name} returned {m['outcomes_per_100_usd']:.2f} per USD 100.")
        if "net_per_dollar" in m:
            notes.append(f"{name} yielded USD {m['net_per_dollar']:.2f} net per dollar, USD {m['net_after_one_reversal_usd']:g} net after one reversal.")
        if re.search(r"order starts|form.submission|assigned test|blank", question):
            for x in m["upstream"]:
                if x["qualified_pct"] is not None:
                    notes.append(f"{name}: {m['qualifying_outcomes']}/{x['count']} {x['event']} = {x['qualified_pct']:.2f}% qualified.")
            if z.get("numerator") == 0:
                notes.append(f"Measured zero in {z['denominator']} reviews clears the limit.")
        if re.search(r"another dollar|expand", question) and m.get("additional_scope_room_usd"):
            notes.append(f"{name} has USD {m['additional_scope_room_usd']:g} of unused scope capacity.")

    for m in allrows:
        if m["eligible"] and m["limit_id"] and not m["placement_cap_usd"]:
            notes.append(f"{label(m)} blocked by {m['limit_id']}.")
            if left and "reopen" in question and m["secondary"]["meets_limit"] and m["primary"]["value"] is not None:
                notes.append(f"Seek new approval there for USD {left:g} at historical USD {m['primary']['value']:.2f} per result.")
    return notes
