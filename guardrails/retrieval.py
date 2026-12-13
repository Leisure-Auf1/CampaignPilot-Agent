"""Ephemeral per-request index. Metadata filtering precedes tokenization and embedding."""
from collections import Counter
import math
import re

def scope(c):
    return [n for n in c.get("notes",[]) if n["client"]==c["client"] and n["market"]==c["market"]
            and n["known"]<=c["as_of"]<=n["expires"] and n["approved"] is True]

def search(c, query, seen=()):
    from clarity import encode
    docs=[d for d in scope(c) if d["ref"] not in seen]
    if not docs:
        return []
    def words(t):
        return Counter(re.findall(r"\w+",t.casefold()))
    tokens=[words(d["text"]) for d in docs]
    n=len(docs)
    avg=sum(sum(t.values()) for t in tokens)/n or 1
    df=Counter(w for t in tokens for w in t)
    idf={w:math.log(1+(n-df[w]+.5)/(df[w]+.5)) for w in words(query)}
    vectors=encode([query]+[d["text"] for d in docs])
    ranked=[]
    for d,t,v in zip(docs,tokens,vectors[1:],strict=True):
        lexical=sum(weight*t[w]*2.2/(t[w]+1.2*(.25+.75*sum(t.values())/avg)) for w,weight in idf.items())
        cosine=float(v@vectors[0])
        score=.65*cosine+.35*lexical/(1+lexical)
        ranked.append(dict(ref=d["ref"],kind=d["kind"],text=d["text"],
                           semantic=round(cosine,4),bm25=round(lexical,4),score=round(score,4)))
    # Mandatory customer direction can never be displaced by a high-scoring background note.
    return sorted(ranked,key=lambda d:(d["kind"]!="direction",-d["score"],d["ref"]))[:2]
