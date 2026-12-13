"""Host preflight. Unsupported instructions must not become actionable by omission."""
from datetime import date
import re

def preflight(case):
    c=case
    names=c["options"]
    if not 2<=len(names)<=6 or len(set(names))!=len(names) or not all(
            re.fullmatch("[A-Za-z][A-Za-z0-9]{0,23}",n) and n.lower() not in ("hold","none") for n in names):
        raise ValueError("unsupported placement list")
    if len(c["request"])>600:
        raise ValueError("manual review: brief exceeds supported length")
    metrics=c["metrics"]
    reserved={"ref","option","known","cents","returns","reviewed","status","market","sources","unclear"}
    if not 2<=len(metrics)<=6 or set(metrics)&reserved or any(
        not re.fullmatch("[a-z_]{2,32}",k) or not isinstance(v,list) or not 1<=len(v)<=5
        or any(not isinstance(x,str) or not 1<=len(x)<=65 for x in v) for k,v in metrics.items()):
        raise ValueError("invalid measurement dictionary")
    if "art" in c and (set(c["art"])!=set(names) or c.get("approved_colour") not in ("red","green","blue")):
        raise ValueError("missing approvals")
    def money(n):
        return type(n) is int and 0<=n<10**10
    def day(x):
        if date.fromisoformat(x).isoformat()!=x:
            raise ValueError("invalid ISO day")
    day(c["as_of"])
    if not money(c["wallet"]):
        raise ValueError("invalid wallet")
    labels={names[0].casefold() for names in metrics.values()}
    if len(labels)!=len(metrics) or "unclear" in labels:
        raise ValueError("duplicate label")
    for table in (c["ledger"],c["ledger_rows"]):
        if len({x["ref"] for x in table})!=len(table):
            raise ValueError("duplicate evidence")
    for x in c["ledger"]:
        day(x["effective"])
        day(x["reported"])
        if set(x["limits"])!=set(names) or not all(money(n) for n in [x["total"],*x["limits"].values(),
              x["max_return_pct"]]) or x["max_return_pct"]>100:
            raise ValueError("invalid authorization")
    for x in c["ledger_rows"]:
        day(x["known"])
        if x["status"] not in ("pending","closed"):
            raise ValueError("unknown settlement status")
        if x["status"]=="closed" and (not all(money(x[k]) for k in [*metrics,"returns","reviewed","cents"])
                                     or x["returns"]>x["reviewed"] or not x["cents"]):
            raise ValueError("invalid performance evidence")

    notes=c.get("notes",[])
    if len(notes)>48 or (notes and not c.get("client")):
        raise ValueError("invalid note scope")
    refs=set()
    for note in notes:
        day(note["known"])
        day(note["expires"])
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}",note["ref"]) or note["ref"] in refs:
            raise ValueError("invalid note reference")
        refs.add(note["ref"])
        if (note["kind"] not in ("direction","background") or type(note["approved"])!=bool
                or not isinstance(note["text"],str) or not 1<=len(note["text"])<=240):
            raise ValueError("invalid note")
    if any(len(str(x["ref"]))>48 for table in (c["ledger"],c["ledger_rows"]) for x in table):
        raise ValueError("reference too long")
    if len(c["ledger_rows"])>3000:
        raise ValueError("review large evidence batches separately")
