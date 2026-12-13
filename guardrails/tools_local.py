"""Capability-limited tools. All input records are provided by value."""
from fractions import Fraction
from datetime import date
from budget import resolve

def terms(c,model=None):
    day=date.fromisoformat(c["as_of"])
    signed=[x for x in c["ledger"] if x["market"]==c["market"] and
            max(date.fromisoformat(x["effective"]),date.fromisoformat(x["reported"]))<=day]
    if not signed:
        return None
    signed.sort(key=lambda x:(x["effective"],x["reported"]),reverse=True)
    rule=signed[0]
    if len(signed)>1 and all(rule[k]==signed[1][k] for k in ("reported","effective")):
        return None
    money=[c["wallet"],rule["total"],*rule["limits"].values()]
    if any(type(v)!=int or v<0 for v in money) or set(rule["limits"])!=set(c["options"]):
        return None
    return {k:rule[k] for k in ("ref","max_return_pct")}|resolve(c,rule,model)


def results(c):
    book={}
    for x in c["ledger_rows"]:
        name=x["option"]
        if (x["market"]!=c["market"] or x["known"]>c["as_of"] or name not in c["options"]):
            continue
        if x["status"]!="closed":
            continue
        keys=(*c["metrics"],"reviewed","returns","cents")
        if any(type(x[k])!=int or x[k]<0 for k in keys) or not x["cents"]:
            continue
        record=book.setdefault(name,{k:0 for k in keys}|{"sources":[]})
        for k in keys:
            record[k]+=x[k]
        record["sources"].append(x["ref"])
    return book


def trial(c):
    study=c["study"]
    if not study["randomized"] or study["settled"]>c["as_of"] or not all(study["samples"]):
        return None
    return dict(ref=study["ref"],variable=study["variable"],metric=study["metric"],arms=[
        dict(events=n,assigned=d,rate=round(n/d,5)) for n,d in zip(study["events"],study["samples"],strict=True)],
        conclusion="Observed rates only. No proven lift.")


def assess(s):
    facts=s["facts"]
    rule=facts.get("terms")
    allowed={}
    if not rule or not rule["ceiling"]:
        return allowed
    for name,x in facts.get("outcomes",{}).items():
        if not x["reviewed"] or x["returns"]*100>rule["max_return_pct"]*x["reviewed"]:
            continue
        if "art" in s["case"] and name not in facts.get("artwork",{}).get("approved",[]):
            continue
        if rule["limits"][name]>0 and x[s["goal"]]>0:
            allowed[name]=float(Fraction(x[s["goal"]]*100,x["cents"]))
    return allowed


