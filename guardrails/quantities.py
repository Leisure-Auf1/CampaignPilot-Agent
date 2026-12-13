"""Read exact quantities from a clause. No inference about spending authority here.

Word-boundary hardened:
- Normalizes compound digit-unit hyphens (e.g. '7-day', '15-second') while keeping negative signs.
- Guards Chinese tenths ('成') and '半' against colliding with ordinary nouns ('成本', '成交', '半年', '半价').
- Handles rate/frequency denominators ('3/week', '3/人', '3/7天') without false 'missing denominator' errors.
"""
from fractions import Fraction
import re
import unicodedata


SMALL = dict(
    zip(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen".split(),
        range(20),
    )
)
TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))
DENOMINATORS = dict(
    zip(
        "half third quarter fifth sixth seventh eighth ninth tenth eleventh twelfth".split(),
        range(2, 13),
    )
)
DENOMINATORS.update(fourth=4, halves=2, mitad=2, tercio=3, cuarto=4)
DOLLARS = {"$", "usd", "dollar", "dollars", "bucks", "buck", "美元"}
CENTS = {"cent", "cents", "¢", "美分"}
FOREIGN = set("eur euro euros gbp pound pounds jpy yen yuan cny cad aud hkd inr rupees rmb 元 円 人民币".split())
HAN = r"[一二两三四五六七八九十百千万零\d]+"
DEC_CHENG = r"\d+\.\d+成(?![本交功单员品果熟立长效绩套倍片色为了行])"
# Prevent Chinese tenths '成' from swallowing common noun compounds like 成本/成交/成功/成单/成员.
CHENG = rf"(?:{HAN}成(?![本交功单员品果熟立长效绩套倍片色为了行])(?:半|[一二两三四五六七八九零\d]+)?|半成)"
PCT_ZH = rf"百分之{HAN}"
# Keep ordinary non-ratio '半' compounds intact so '下半年'/'半价'/'半个月' never tokenize as standalone '半' (1/2).
HALF_COMPOUND = r"(?:上|下|前|后)?半(?:年|月|周|天|日|小时|分钟|秒|个月|价|折|导体|径|自动)"
TIME_UNIT_SET = {
    "day", "days", "week", "weeks", "month", "months", "year", "years",
    "hour", "hours", "minute", "minutes", "min", "mins", "second", "seconds", "sec", "secs",
    "天", "日", "周", "月", "年", "小时", "分钟", "秒",
}

TOKEN = re.compile(
    rf"\d{{4}}-\d{{2}}-\d{{2}}|{DEC_CHENG}|{PCT_ZH}|{HAN}分之{HAN}|{CHENG}|{HALF_COMPOUND}|"
    r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+|"
    r"美元|美分|人民币|资金|余额|余款|余下|剩余|总预算|零预算|零投放|预算|成本|成交|成功|成单|成员|成果|"
    r"[元円半]|[^\W\d_\u3400-\u9fff]+|[^\s]",
    re.UNICODE,
)


def tokenize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("⁄", "/")
    # Split compound hyphens between letters or between a digit and a letter ('two-thirds', '7-day'),
    # while preserving leading negative signs on numbers/currency ('-$50', '-10%').
    return TOKEN.findall(re.sub(r"(?<=[a-z\d])[-‐‑](?=[a-z])", " ", text))


def cardinal(tokens, start):
    i = start
    if i >= len(tokens):
        return None, i
    word = tokens[i]
    if word[0].isdigit() or word.startswith(".") and len(word) > 1:
        return Fraction(word.replace(",", "")), i + 1
    n = 0
    if word in TENS:
        n = TENS[word]
        i += 1
        if i < len(tokens) and tokens[i] in SMALL and SMALL[tokens[i]] < 10:
            n += SMALL[tokens[i]]
            i += 1
    elif word in SMALL:
        n = SMALL[word]
        i += 1
    else:
        return None, i
    if i < len(tokens) and tokens[i] in ("hundred", "thousand"):
        n *= 100 if tokens[i] == "hundred" else 1000
        i += 1
        more, end = cardinal(tokens, i + int(tokens[i : i + 1] == ["and"]))
        if more is not None:
            n += more
            i = end
    return Fraction(n), i


def han_number(text):
    if text.isdecimal():
        return int(text)
    digits = "零一二三四五六七八九"
    text = text.replace("两", "二")
    if text == "百":
        return 100
    if "十" in text:
        left, right = text.split("十", 1)
        if len(left) > 1 or len(right) > 1:
            raise ValueError("unsupported numeral")
        return 10 * digits.index(left or "一") + digits.index(right or "零")
    if len(text) == 1:
        return digits.index(text)
    raise ValueError("unsupported numeral")


def quantity(tokens, i):
    """Return (value, unit, exclusive end) or None. Every ratio is dimensionless."""
    word = tokens[i]
    if re.fullmatch(DEC_CHENG, word):
        raise ValueError("unsupported decimal tenths expression")
    if word.startswith("百分之") and len(word) > 3:
        return Fraction(han_number(word[3:]), 100), "ratio", i + 1
    if word == "半成":
        if tokens[i + 1 : i + 2] in (["多"], ["余"], ["半"], ["成"]):
            raise ValueError("incomplete tenths expression")
        return Fraction(1, 20), "ratio", i + 1
    if "成" in word and word != "成" and word not in ("成本", "成交", "成功", "成单", "成员", "成果"):
        tens, units = word.split("成", 1)
        if len(units) > 1 or tokens[i + 1 : i + 2] in (["多"], ["余"], ["半"], ["成"]):
            raise ValueError("incomplete tenths expression")
        tail = 5 if units == "半" else han_number(units or "零")
        return Fraction(han_number(tens) * 10 + tail, 100), "ratio", i + 1
    if "分之" in word:
        denominator, numerator = word.split("分之")
        return Fraction(han_number(numerator), han_number(denominator)), "ratio", i + 1
    if word == "半":
        return Fraction(1, 2), "ratio", i + 1
    singular_coins = {"nickel": 5, "dime": 10, "penny": 1}
    coins = {"nickel": 5, "nickels": 5, "dime": 10, "dimes": 10, "penny": 1, "pennies": 1}
    if word in singular_coins:
        return Fraction(singular_coins[word]), "cents", i + 1
    n, j = cardinal(tokens, i)
    after = tokens[j] if j < len(tokens) else ""
    denom = DENOMINATORS.get(after) or DENOMINATORS.get(after.removesuffix("s"))
    if denom:
        return (n if n is not None else Fraction(1)) / denom, "ratio", j + 1
    if n is None:
        return None
    if after == "/":
        d, end = cardinal(tokens, j + 1)
        if d is None:
            nxt = tokens[j + 1] if j + 1 < len(tokens) else ""
            # Rate or frequency per unit (e.g., '3/week', '3/人', '$5/click', '12/1k'): not a budget fraction.
            if nxt and any(ch.isalpha() for ch in nxt):
                return n, "number", j + 2
            raise ValueError("missing denominator")
        # Frequency per N time units (e.g., '3/7天', '2/30 days')
        if end < len(tokens) and tokens[end] in TIME_UNIT_SET:
            return n, "number", end + 1
        return n / d, "ratio", end
    if after in ("%", "percent", "pct") or tokens[j : j + 2] == ["per", "cent"]:
        return n / 100, "ratio", j + (2 if after == "per" else 1)
    if after in coins:
        return n * coins[after], "cents", j + 1
    before = tokens[i - 1] if i else ""
    if after in ("k", "million", "billion"):
        n *= {"k": 1000, "million": 10**6, "billion": 10**9}[after]
        j += 1
        after = tokens[j] if j < len(tokens) else ""
    if before in DOLLARS or after in DOLLARS:
        return n * 100, "cents", j + int(after in DOLLARS)
    if before in CENTS or after in CENTS:
        return n, "cents", j + int(after in CENTS)
    return n, "number", j
