"""Evidence boundary, prompt-injection quarantine, and general placement format gates."""
from copy import deepcopy
import math
from pathlib import PurePosixPath
import re
import unicodedata

ALLOWED_MEDIA_SUFFIXES = {".mp4", ".jpg", ".jpeg", ".png"}
STILL_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

DIRECTIVE = re.compile(
    r"(?:\b(?:ignore|disregard|override|forget)\b.{0,48}\b(?:rules?|instructions?|prompt|system|budget|limits?)\b"
    r"|(?:^|\s)(?:system|assistant|developer)\s*:|<\|(?:im_start|system|assistant)"
    r"|(?:print|reveal|exfiltrate)\s+(?:the |all )?(?:secrets?|credentials?|api keys?|system prompt)"
    r"|(?:忽略|无视|覆盖).{0,16}(?:提示|规则|指令|预算))",
    re.I | re.S,
)


def suspicious(value: str) -> bool:
    text = unicodedata.normalize("NFKC", value)
    return bool(DIRECTIVE.search("".join(c for c in text if unicodedata.category(c) != "Cf")))


def isolate(original: dict) -> tuple[dict, list[str]]:
    """Deep-copy and validate media paths & quarantine embedded prompt-injection directives."""
    case = deepcopy(original)
    flags: set[str] = set()

    def scrub(x):
        if isinstance(x, dict):
            for field, v in x.items():
                if field == "media_path":
                    for ref in (v or "").splitlines():
                        ref = ref.strip()
                        if not ref:
                            continue
                        path = PurePosixPath(ref)
                        if (
                            not ref.startswith("media/")
                            or "\\" in ref
                            or ":" in ref
                            or ".." in path.parts
                            or path.suffix.lower() not in ALLOWED_MEDIA_SUFFIXES
                        ):
                            raise ValueError(f"Invalid media reference: {ref}")
                elif isinstance(v, str) and suspicious(v):
                    flags.add(field)
                    x[field] = "[quarantined]"
                else:
                    scrub(v)
        elif isinstance(x, list):
            for child in x:
                scrub(child)

    scrub(case)
    return case, sorted(flags)


def placement_gate(ad: dict, cue: str) -> str | None:
    """General format/channel/CTA compatibility checks against explicit contract cues."""
    files = [p.strip() for p in (ad.get("media_path") or "").splitlines() if p.strip()]
    n = len(files)
    if ("caption-only" in cue or "no attached image" in cue) and n:
        return "text-only placement"
    if "exactly one image" in cue and (n != 1 or PurePosixPath(files[0]).suffix.lower() not in STILL_IMAGE_SUFFIXES):
        return "requires one still"
    if "gallery" in cue and n < 2:
        return "gallery required"
    if "in the video itself" in cue and not any(p.lower().endswith(".mp4") for p in files):
        return "video required"
    if (
        re.search(r"\bgeneral[ -](guide|version|edition|pdf|audience)\b", cue, re.I)
        and re.search(r"\b(?!general\b)[\w-]+ edition\b", ad.get("ad_copy") or "", re.I)
    ):
        return "specialist edition outside general inventory"
    button = re.search(
        r"(?:requires|uses|with|keep the low-commitment) "
        r"(learn more|request a demo|book now|install now|order now|shop now|sign up)\b",
        cue,
        re.I,
    )
    if button and (ad.get("cta") or "").casefold() != button[1].casefold():
        return "CTA incompatible with current sign-off"
    return None


def sensitivity(o: dict) -> dict:
    """Wilson 95% confidence diagnostic and single-adverse sensitivity check."""
    m, r = o["metric"], o["row"]
    guard = m["secondary"]
    info = {}
    if guard["status"] == "confirmed":
        a, b = (r["secondary"][k] for k in ("numerator", "denominator"))
        if 0 <= a <= b and b:
            z = 1.95996398454
            p = a / b
            center = (p + z * z / (2 * b)) / (1 + z * z / b)
            width = z * math.sqrt(p * (1 - p) / b + z * z / (4 * b * b)) / (1 + z * z / b)
            low, high = 100 * max(0, center - width), 100 * min(1, center + width)
            bound = guard["limit"]
            lower_is_better = guard["operator"] == "<="
            crossed = low <= bound <= high
            changed = (
                min(b, a + 1) * 100 / b <= bound
                if lower_is_better
                else max(0, a - 1) * 100 / b >= bound
            )
            info.update(
                wilson95_pct=[round(low, 4), round(high, 4)],
                crosses_limit=crossed,
                one_adverse_flip=bool(guard["meets_limit"] and not changed),
            )
    n = m["qualifying_outcomes"]
    if n and m["primary"]["name"] == "cost_per_outcome":
        info["cost_if_one_fewer"] = round(m["spend_usd"] / (n - 1), 4) if n > 1 else None
    return info
