"""Source-bound rollout constraints with clean separation from ordinary marketing metrics.

Design principles:
- Exact integer-cent arithmetic (Fraction / divmod): reserves round UP, spend caps round DOWN.
- Never choke open-ended briefs containing ordinary KPIs, time windows, frequency caps,
  unit prices, conversion/retention rates, or local creative exclusions before the LLM Agent.
- Comma-aware clause splitting separates multi-cap English lists without breaking thousand commas.
- Object-aware pause detection distinguishes global spending freezes from local creative exclusions.
"""
from datetime import date
from fractions import Fraction
import re
import unicodedata

from quantities import CENTS, DOLLARS, FOREIGN, HAN, cardinal, han_number, quantity, tokenize


ISSUE = "confirm spending authority"
QUESTION = (
    "What USD amount or share may we spend now? Please specify the base, "
    "any amount to reserve, applicable placements and effective dates."
)
FINANCE = set(
    "spend spending spent use deploy allocate allocation commit commitment pay invest investment "
    "budget fund funds funding pool wallet balance allowance cash money outlay rollout total "
    "combined limit cap ceiling maximum authorized authorised permission stop exceed "
    "save reserve retain leave keep hold unspent uncommitted unused aside earmark "
    "reserva fondos gasto".split()
)
KEEP = set("save reserve reserved retain unspent uncommitted untouched unused aside earmark withheld reserva".split())
COUNTS = set(
    "day days months month weeks week hours hour seconds second sec secs s ms minute minutes min mins year years "
    "campaign campaigns channels channel creatives creative placements placement ads ad regions region outlets outlet "
    "events clicks conversions orders results times options option source sources "
    "views impressions leads installs bookings downloads signups users sessions customers "
    "天 日 周 月 年 小时 分钟 秒 次 个 条 人 单 位 套 版 帧 张 支 款".split()
)
WALLET = {"wallet", "balance", "cash", "remaining", "left", "余额", "余款", "余下", "剩余"}
SITES = {"channel", "placement", "outlet", "site", "ad", "option", "region"}
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
CLAUSE = re.compile(
    r"[;；。!?\n]|\.(?!\d)"
    r"|\b(?:and|but|with|while)\s+(?=(?:(?:only|just|strictly|merely|still|also|then|please|otherwise|instead|simply|exclusively)\s+)*"
    r"(?:spend|save|reserve|retain|leave|keep|hold|cap(?:ping)?|limit(?:ing)?|restrict(?:ing)?|invest|allocate|deploy|fund|commit|use|pay|put|withhold|earmark|"
    r"do\s+not\s+(?:spend|exceed|invest|allocate|deploy|use|fund)|don['’]t\s+(?:spend|exceed|invest|allocate|deploy|use|fund)|"
    r"no\s+(?:single\s+|one\s+)?(?:channel|platform|placement|more\s+than)|"
    r"each\s+(?:channel|platform|placement)|every\s+(?:channel|platform|placement)|any\s+(?:single\s+)?(?:channel|platform|placement)|"
    r"at\s+most|no\s+more\s+than|up\s+to|max(?:imum)?)\b)"
    r"|(?:并且|但是|但|同时|不过|其中|且|而且)(?=(?:只|仅|最多|至多|不超过|不超|不得超过|不高于|保留|预留|留出|留着|留下|留作|动用|花费|投放|支出|预算|余额|单|每|各|任一|[A-Za-z0-9_\u4e00-\u9fff]{1,16}(?:渠道|平台)?(?:最多|至多|不超过|不超|不得超过|不高于|上限|封顶|占比)))",
    re.I,
)

# Bilingual canonical channel/platform aliases (general marketing domain only).
CHANNEL_ALIASES = {
    "meta": ("meta", "facebook", "fb", "instagram", "ig"),
    "google": ("google", "google ads", "google_ads", "谷歌"),
    "tiktok": ("tiktok", "tik tok", "抖音", "douyin"),
    "youtube": ("youtube", "油管"),
    "search": ("paid search", "paid_search", "search", "sem", "搜索广告", "搜索"),
    "social": ("paid social", "paid_social", "social", "社交媒体", "社交广告", "社交"),
    "display": ("display", "gdn", "展示广告", "展示", "信息流"),
    "video": ("short video", "short_video", "video", "ott", "ctv", "短视频", "视频广告", "视频"),
    "shopping": ("shopping", "pla", "购物广告", "购物", "电商"),
    "email": ("email", "edm", "邮件"),
    "native": ("native", "原生广告", "原生"),
    "wechat": ("wechat", "微信", "朋友圈"),
    "xiaohongshu": ("xiaohongshu", "xhs", "小红书"),
    "pinterest": ("pinterest",),
    "reddit": ("reddit",),
    "linkedin": ("linkedin", "领英"),
    "snapchat": ("snapchat", "snap"),
    "twitter": ("twitter",),
}

_TOTAL_SCOPE_RE = re.compile(
    r"\b(?:total|overall|combined|across\s+all(?:\s+(?:channels?|platforms?|placements?))?|all\s+(?:channels?|platforms?|placements?))\b"
    r"|总计|合计|跨渠道|所有渠道|全部渠道|全渠道|所有平台|全部平台",
    re.I,
)
_EACH_PLATFORM_RE = re.compile(
    r"\b(?:each|per|every|any\s+(?:single|one)?|no\s+(?:single|one)?)\s+platform\b"
    r"|(?:单个?|每个?|任一|单一|各)平台",
    re.I,
)
_EACH_CHANNEL_RE = re.compile(
    r"\b(?:each|per|every|any\s+(?:single|one)?|no\s+(?:single|one)?)\s+channel\b"
    r"|(?:单个?|每个?|任一|单一|各)渠道",
    re.I,
)

# Explicit prohibition on creating/launching/running/proposing NEW experiments/A/B tests.
EXPERIMENT_PROHIBITION_RE = re.compile(
    r"\b(?:do\s+not|don['’]t|never|must\s+not|cannot|may\s+not|forbid(?:s|den)?|prohibit(?:s|ed)?|ban(?:s|ned)?|refrain\s+from|avoid|skip|without)\s+"
    r"(?:(?:(?:create|creating|launch(?:ing)?|run(?:ning)?|start(?:ing)?|propose|proposing|design(?:ing)?|recommend(?:ing)?|add(?:ing)?|set(?:ting)?\s+up|initiate|initiating|plan(?:ning)?|schedule|scheduling|conduct(?:ing)?|execute|executing|fund(?:ing)?|spend(?:ing)?(?:\s+(?:any\s+)?(?:budget|funds|money))?\s+on)(?:\s+(?:or|and)\s+)?){1,3}\s+)?"
    r"(?:any\s+|further\s+|additional\s+|more\s+|follow[- ]?up\s+|controlled\s+|future\s+|new\s+)*"
    r"(?:new\s+|follow[- ]?up\s+|future\s+)?(?:experiments?|a/b\s+tests?|ab\s+tests?|split\s+tests?|controlled\s+tests?|message\s+tests?|creative\s+tests?|tests?|trials?)\b"
    r"|\bno\s+(?:new\s+|further\s+|additional\s+|more\s+|future\s+|follow[- ]?up\s+|controlled\s+)?"
    r"(?:experiments?|a/b\s+tests?|ab\s+tests?|split\s+tests?|follow[- ]?up\s+tests?|testing|trials?)\b"
    r"(?!\s+(?:was|were|has\s+been|have\s+been|had\s+been|existed|ran|occurred|completed)\b)"
    r"|\b(?:new\s+|future\s+|follow[- ]?up\s+)?(?:experiments?|a/b\s+tests?|ab\s+tests?|split\s+tests?)\s+(?:are|is)\s+"
    r"(?:not\s+allowed|not\s+permitted|prohibited|forbidden|disallowed|banned|off\s+the\s+table|disapproved|paused|frozen|disabled)\b"
    r"|\bzero\s+(?:new\s+)?(?:experiments?|a/b\s+tests?|ab\s+tests?|split\s+tests?)\b"
    r"|(?:不要|不得|禁止|严禁|不准|不许|切勿|勿|不可|不能|无需|不需要|暂不|不再|别)\s*(?:再|继续)?\s*"
    r"(?:(?:提出|发起|新建|创建|启动|开展|进行|安排|设计|推荐|规划|新增|做|跑|上线|为|给)(?:或|或者|和|与|及|、)?){0,3}\s*"
    r"(?:任何|新的?|额外|后续|对照|拆分|随机)?\s*(?:新)?(?:实验|试验|a/b\s*测试|ab\s*测试|分组测试|对照测试|测试方案|实验方案|测试)(?!结果|数据|报告|记录|已)"
    r"|(?:不|未|无)(?:(?:发起|新建|创建|提出|开展|新增|安排|做|跑)(?:或|和|与|及|、)?){1,3}\s*(?:任何|新的?)?\s*(?:实验|试验|a/b\s*测试|ab\s*测试|分组测试|对照测试|测试方案|实验方案|测试)"
    r"|(?:新)?(?:实验|试验|a/b\s*测试|ab\s*测试|分组测试|对照测试)\s*(?:被)?(?:禁止|不允许|不予批准|暂缓|取消|关闭)",
    re.I,
)


def _norm_chan_label(val: str) -> str:
    return re.sub(r"[\s\-]+", "_", (val or "").strip().casefold()).strip("_")


def _alias_in_text(alias: str, text_low: str) -> bool:
    if not alias:
        return False
    if re.fullmatch(r"[a-z0-9_ ]+", alias):
        pat = re.escape(alias).replace(r"\ ", r"[\s_-]+").replace(r"\_", r"[\s_-]+")
        return bool(re.search(rf"(?<![a-z0-9_]){pat}(?![a-z0-9_])", text_low))
    return alias in text_low


def build_channel_groups(option_channels):
    """Map canonical channel/platform group keys to delivery IDs and reverse."""
    groups = {}
    option_to_groups = {}
    if not option_channels:
        return groups, option_to_groups
    for opt, meta in option_channels.items():
        if not isinstance(meta, dict):
            continue
        keys = []
        for axis in ("platform", "channel"):
            raw = (meta.get(axis) or "").strip()
            if not raw:
                continue
            gkey = f"{axis}:{_norm_chan_label(raw)}"
            groups.setdefault(gkey, []).append(opt)
            if gkey not in keys:
                keys.append(gkey)
        option_to_groups[opt] = keys
    return groups, option_to_groups


def _aliases_for_value(norm_val: str) -> set[str]:
    aliases = {norm_val, norm_val.replace("_", " ")}
    for canon, syns in CHANNEL_ALIASES.items():
        canon_norms = {_norm_chan_label(s) for s in syns} | {canon}
        if norm_val in canon_norms or any(norm_val.endswith("_" + c) or norm_val.startswith(c + "_") for c in canon_norms if len(c) >= 4):
            aliases.update(syns)
            aliases.add(canon)
    return aliases


def match_channel_scope(quote: str, option_channels=None):
    """Identify whether a budget clause targets a specific channel/platform or each channel/platform.

    Returns (scope, targets) where:
      - scope is None (not channel-scoped), 'each_channel', 'each_platform', or 'channel'
      - targets is list of canonical group keys (e.g. ['platform:meta'] or ['unmatched:tiktok'])
    """
    q_low = unicodedata.normalize("NFKC", quote or "").casefold()
    if _EACH_PLATFORM_RE.search(q_low) and not _TOTAL_SCOPE_RE.search(q_low):
        return "each_platform", []
    if _EACH_CHANNEL_RE.search(q_low) and not _TOTAL_SCOPE_RE.search(q_low):
        return "each_channel", []

    groups, _ = build_channel_groups(option_channels)
    matched_keys = []
    if groups:
        # Check exact/alias matches against active groups in option_channels (prefer platform over channel when same token)
        for axis in ("platform", "channel"):
            for gkey in sorted(k for k in groups if k.startswith(axis + ":")):
                norm_val = gkey.split(":", 1)[1]
                aliases = _aliases_for_value(norm_val)
                if any(_alias_in_text(a, q_low) for a in aliases):
                    matched_keys.append(gkey)
        # If both platform:meta and channel:paid_social matched only because of distinct words, keep both;
        # if a platform and channel share the exact same normalized name (e.g. search/search), deduplicate by preference.
        if matched_keys:
            return "channel", matched_keys

    # Even if a named channel/platform is absent from active options, detect it so it is NEVER
    # conflated with scope='total'!
    if not _TOTAL_SCOPE_RE.search(q_low):
        for canon, syns in CHANNEL_ALIASES.items():
            # Avoid matching generic words like 'video'/'display'/'social' when they only appear in creative exclusions
            if any(_alias_in_text(a, q_low) for a in syns):
                return "channel", [f"unmatched:{canon}"]
    return None, []


def prohibits_new_experiments(text_or_case) -> tuple[bool, str | None]:
    """Detect explicit prohibition on creating/launching/running/proposing NEW experiments.

    Distinguishes prohibitions on NEW experiments from references to historical/completed experiments.
    """
    texts = []
    if isinstance(text_or_case, str):
        texts.append(("request", text_or_case))
    elif isinstance(text_or_case, dict):
        raw_req = text_or_case.get("raw_request")
        if isinstance(raw_req, str) and raw_req:
            texts.append(("raw_request", raw_req))
        req = text_or_case.get("request")
        if isinstance(req, dict) and req.get("question"):
            texts.append(("request", req["question"]))
        elif isinstance(req, str):
            texts.append(("request", req))
        as_of = (req.get("as_of") if isinstance(req, dict) else text_or_case.get("as_of")) or "9999-12-31"
        for n in text_or_case.get("notes", []):
            if (
                n.get("kind") == "direction"
                and n.get("approved") is True
                and n.get("known", "") <= as_of <= n.get("expires", "9999-12-31")
                and n.get("text")
            ):
                texts.append(("direction:" + str(n.get("ref", "")), n["text"]))
    for _src, txt in texts:
        norm = unicodedata.normalize("NFKC", txt)
        for piece in re.split(r"[;；。!?\n]|\.(?!\d)", norm):
            s = piece.strip()
            if not s:
                continue
            m = EXPERIMENT_PROHIBITION_RE.search(s)
            if m:
                return True, s
    return False, None
ZH_RESERVE_RE = re.compile(
    r"(?:保留|预留(?:出)?|留出|留着|留下|留作|留存(?!率)|存留|存起来|扣留|暂留)"
    r"|(?:先|至少|必须|需|要|请|务必)留(?!存率)(?:出|着|下|作|存|给|待|在|[\d一二两三四五六七八九十半$])"
    r"|(?:把|将).{0,16}(?:留(?:着|下|出|作|给|待|在)|存起来|存留)"
    r"|留(?!存率)(?:给|待|在|[\d一二两三四五六七八九十半$]).{0,12}(?:备用|应急|后续|下月|下周|以后|之后|不动|不花|剩余|其余|剩下)",
)


class Unclear(ValueError):
    def __init__(self, reason, source, quote):
        super().__init__(reason)
        self.detail = dict(reason=reason, source=source, quote=quote)


class ShareAmbiguity(ValueError):
    """An inexact quantity or uncertain reference cannot authorize spending."""


class Clarification(Unclear):
    """Preserve the source through the planner and the audit boundary."""


def sources(c):
    yield "request", c["request"], None, None
    for n in c.get("notes", []):
        if (
            n["kind"] == "direction"
            and n["approved"] is True
            and n["client"] == c["client"]
            and n["market"] == c["market"]
            and n["known"] <= c["as_of"] <= n["expires"]
        ):
            yield "direction:" + n["ref"], n["text"], n["known"], n["expires"]


def placement_limit(c):
    """An explicit one-placement mandate limits the allocation, not each placement's share."""
    for source, text, start, end in sources(c):
        for raw in CLAUSE.split(text):
            tokens = tokenize(raw)
            if set(tokens) & {"not", "never"} or any(DATE.fullmatch(t) for t in tokens):
                continue
            for i, (count, site) in enumerate(zip(tokens, tokens[1:])):
                if i and tokens[i - 1] in {"any", "each", "every"}:
                    continue
                if count in ("single", "one", "1") and site in SITES and not set(tokens[i + 2 : i + 3]) & {"cap", "limit"}:
                    return dict(maximum=1, source=source, quote=raw.strip(), effective=start, expires=end)
    return None


def dates(tokens, start, end):
    for i, word in enumerate(tokens):
        if not DATE.fullmatch(word):
            continue
        day = date.fromisoformat(word).isoformat()
        prev = tokens[i - 1] if i else ""
        if prev in ("from", "starting", "since", "effective", "on"):
            start = max(start or day, day)
            if prev == "on" and tokens[i - 2 : i - 1] not in (["effective"], ["starting"]):
                end = min(end or day, day)
        elif prev in ("through", "until", "to"):
            end = min(end or day, day)
        else:
            raise ValueError("ambiguous effective date")
    if start and end and start > end:
        raise ValueError("conflicting effective dates")
    return start, end


# Local creative/format/unit exclusion (must NOT be misclassified as global pause).
CREATIVE_EXCLUSION = re.compile(
    r"(?:不要|不|禁止|切勿|停止|暂停|勿|停掉|跳过|排除)\s*(?:再|继续)?\s*(?:投放|使用|跑|上线|启用|采买)?\s*"
    r"(?:(?:这|那|该|旧|老|第\s*\d+|某|此|单|部分)[^\s，,。；;]{0,12})?"
    r"(?:素材|创意|视频|短视频|长视频|图片|海报|广告图|文案|版位|物料|开屏|弹窗|信息流|图文|卡片|横幅|贴片|banner|slot|creative|video|image|still|reel|carousel|gif|bumper)"
    r"|\b(?:do not|don['’]t|never|avoid|skip|exclude|pause|stop|drop|cut|disable)\s+"
    r"(?:(?:running|using|serving|deploying|funding|showing)\s+)?"
    r"(?:the\s+|this\s+|that\s+|any\s+|our\s+)?"
    r"(?:[\w-]+\s+){0,4}"
    r"(?:creative|creatives|asset|assets|video|videos|image|images|still|stills|banner|banners|"
    r"reel|reels|carousel|carousels|bumper|bumpers|copy|ad\s+unit|ad\s+variant|variant|format|slot|gif|poster|posters)\b",
    re.I,
)

# Global spending prohibition / pause / zero-budget / missing authorization.
# Requires a spending/budget/rollout/all-ads target (or standalone intransitive freeze) so
# local phrases like 'pause the 15s video' or 'after the holiday pause' never trigger a global halt.
STOP = re.compile(
    r"(?:暂停|停止|禁止|不准|不许|切勿|不要|不得|暂不|不再|严禁|不能|不可|不允许|不予|无需|不)"
    r"(?:再|继续|任何|新增|进行|一切|广告|所有|全部|渠道|的|\s)*(?:投放|投钱|花钱|花费|动用|支出|消费|开支|投广告|下单|投入)"
    r"(?!\s*(?:超过|多于|高于|大于|逾|超|过))"
    r"|冻结(?:一切|全部|所有|广告)?(?:投放|支出|花费|预算|资金)?"
    r"|(?:本轮|本次|今日|当前|本期)?零(?:预算|投放|支出|花费)"
    r"|停投|禁投|封存全部|(?:保留|留存)(?:全部|所有)(?:预算|余额|资金)"
    r"|(?:未获|没有|未经|未|尚未|未予|未被|取消|撤销)(?:得)?(?:投放|支出)?(?:授权|批准)"
    r"|(?:授权|许可|批准).{0,12}(?:失效|过期|到期了|撤销|未生效|尚未生效|取消)"
    r"|(?:明天|明日|下周|下月|后天).{0,10}(?:授权|生效|才可|才准|才能|才允许)"
    r"|\b(?:(?:pause|suspend|freeze|halt)\s+(?:all\s+)?(?:spend(?:ing)?|ads|advertising|campaigns?|rollout|budget|investment|funding|allocation|now|today|for\s+now|this\s+(?:week|cycle|round))"
    r"|(?:all\s+)?(?:spending|spend|budget|rollout|campaigns?)\s+(?:is|are)\s+(?:paused|suspended|frozen|halted)"
    r"|withhold\s+all|hold\s+off(?:\s+on\s+(?:spending|rollout|ads))?|hold\s+(?:all\s+)?spending"
    r"|stop\s+spending|stop\s+(?:all\s+)?(?:ads|advertising|campaigns?)"
    r"|zero\s+(?:budget|spend|spending|allocation)"
    r"|no\s+(?:new\s+|more\s+|further\s+|ad\s+)?(?:spend(?:ing)?|investment|funding|outlay|ads|allocation|budget|authorization)"
    r"|(?:do\s+not|don['’]t|never|must\s+not|cannot|may\s+not)\s+(?:spend|invest|allocate|deploy|advertise|"
    r"use\s+(?:the\s+|any\s+)?(?:budget|funds|money))"
    r"(?!\s+(?:(?:any\s+)?more\s+than|over|above|beyond|in\s+excess\s+of|past))"
    r"|(?:do\s+not|don['’]t|never|must\s+not|cannot|may\s+not)\s+fund\s+"
    r"(?:anything|any\s+(?:channels?|placements?|campaigns?|ads?|options?)|"
    r"this\s+(?:cycle|campaign|rollout)|the\s+(?:rollout|campaign|ads?|channels?))"
    r"(?=\s*(?:$|[.,;!?]|today|now|yet|until|while|for))"
    r"|(?:retain|reserve|keep|hold\s+back)\s+(?:the\s+)?(?:entire|all|full)\s+(?:balance|budget|wallet|funds)"
    r"|(?:not|never)\s+(?:yet\s+)?(?:authori[zs]ed|permitted|allowed|approved)"
    r"|(?:authori[zs]ation|approval|permission|authority).{0,40}(?:expired|revoked|withdrawn|tomorrow|next\s+week|not\s+yet\s+effective)"
    r"|(?:expired|revoked|pending)\s+(?:authori[zs]ation|approval|permission)"
    r"|(?:only\s+|not\s+)?until\s+tomorrow|(?:spending|spend|investment)\s+(?:is\s+)?(?:forbidden|prohibited|banned|on\s+hold))\b",
    re.I,
)

GRANT = re.compile(r"授权|批准|许可|允许|才可|仅限|生效|\b(?:authori[zs](?:ation|ed)|permission|permitted|allowed|approval)\b", re.I)

# General structural patterns for ordinary non-budget commercial/marketing metrics,
# frequency caps, attribution windows, and unit economics (stripped before binding budget caps).
NON_BUDGET_PHRASE = re.compile(
    r"\b(?:frequency|freq)\s+(?:cap|limit)\b[^,;。；]*"
    r"|频(?:控|次(?:上限|限制)?)[^，,；;。]*"
    r"|\b\d+(?:\.\d+)?\s*[-\s]?(?:day|week|month|hour|minute|second)s?\s+"
    r"(?:attribution|lookback|review|conversion|click|view|retention|test|flight|delivery|cookie)?\s*"
    r"(?:window|period|cycle|horizon)\b"
    r"|\d+\s*(?:天|日|周|月|小时)(?:归因|回溯|观察|统计|复盘|投放|留存)?(?:窗口|周期|期)"
    r"|(?:(?<![A-Za-z])(?:cpa|cpc|cpm|ctr|cvr|vtr|roas|roi|aov|ltv|cac|ecpm|ecpa|arpu|rpv|"
    r"retention|conversion|click[- ]through|bounce|recall|open|viewability|invalid\s+traffic|completion|churn|return|refund|uninstall|"
    r"unit\s+price|retail\s+price|average\s+order\s+value|order\s+value|gross\s+margin|margin|discount|"
    r"rate|ratio|lift|cost\s+per|price\s+per)(?![A-Za-z])"
    r"|客单价|单价|售价|均价|转化成本|获客成本|点击成本|千次曝光成本|转化率|点击率|留存率|复购率|跳出率|完播率|退货率|退款率|毛利率|折扣|率|成本|费用)"
    r"\s*(?:target|goal|cap|limit|was|were|is|are|of|at|to|by|reached|rose|grew|fell|dropped|under|below|above|over|not\s+exceed|不超过|控制在|为|是|达|达到|约|不高于|不低于|低于|小于|高于|大于|<=|>=|<|>|≤|≥|:|：|=|\s){0,4}"
    r"(?:\$\s*|USD\s*|¥\s*|RMB\s*)?\d+(?:,\d{3})*(?:\.\d+)?\s*(?:%|percent(?![A-Za-z])|pct(?![A-Za-z])|元|美元|块|x(?![A-Za-z])|倍|/\w+)?",
    re.I,
)

CORRECTION = re.compile(r"(?:不再限制|不要限制在|不要按)\s*\d+(?:\.\d+)?\s*%\s*(?:限制)?")
REPORT = re.compile(r"(?:上月消耗|营收|已消耗|已花费|已支出|(?:当前|剩余)?余额|总预算)\s*\$\s*([\d,]+(?:\.\d+)?)")
CNY_RATIO = re.compile(rf"每\s*({HAN})\s*(美元|元)\s*(?:最多|至多|只准|只可|只允许|仅准|仅可|仅允许|只|仅|可)?(?:花费?|动用|支出)\s*({HAN})\s*\2")
ENG_RATIO = re.compile(
    r"for every ([a-z\d -]+) dollars? in (?:the |our )?(?:wallet|balance),? "
    r"(?:only |at most )?([a-z\d -]+) may be spent",
    re.I,
)

_HAS_QTY_RE = re.compile(
    r"\d|%|/|成|分之|\$|USD|\b(?:half|third|thirds|quarter|quarters|fourth|fourths|fifth|fifths|one|two|three|four|five|ten|twenty|thirty|forty|fifty)\b",
    re.I,
)
_CAP_LEAD_RE = re.compile(
    r"^(?:and\s+)?(?:cap|limit|spend|allocate|reserve|retain|keep|hold|put|use|restrict|max|maximum|at\s+most|no\s+more\s+than|up\s+to)\b",
    re.I,
)
_NO_SPLIT_LEAD_RE = re.compile(r"^(?:or|nor|not|unless|except|if|plus|minus)\b", re.I)


def _split_english_commas(segment: str) -> list[str]:
    """Split comma-separated English multi-cap clauses without breaking thousand separators ($1,200)
    or lead-in prepositional phrases ('Of the balance, spend 40%')."""
    if ENG_RATIO.search(segment):
        return [segment]
    # Only consider commas followed by whitespace (never thousand separators like 1,200).
    raw_parts = re.split(r",\s+", segment)
    if len(raw_parts) <= 1:
        return [segment]
    merged: list[str] = [raw_parts[0]]
    for part in raw_parts[1:]:
        p = part.strip()
        if not p:
            continue
        prev = merged[-1]
        # Never split genuine ambiguity/condition continuations ('Spend $100, or $200').
        if _NO_SPLIT_LEAD_RE.match(p):
            merged[-1] = prev + ", " + p
            continue
        # Split when right side explicitly starts a cap/spend verb OR both sides independently carry quantities.
        prev_has_qty = bool(_HAS_QTY_RE.search(prev))
        part_has_qty = bool(_HAS_QTY_RE.search(p))
        if (prev_has_qty and part_has_qty) or (prev_has_qty and _CAP_LEAD_RE.match(p)):
            merged.append(p)
        else:
            merged[-1] = prev + ", " + p
    return merged


def clauses(text):
    """Separate sentences, Chinese commas, and comma-separated multi-cap English clauses."""
    for raw in CLAUSE.split(text):
        for zh_piece in re.split(r"[，、]", raw):
            zh_piece = zh_piece.strip()
            if not zh_piece:
                continue
            for en_piece in _split_english_commas(zh_piece):
                if en_piece.strip():
                    yield en_piece.strip()


def ratio_phrase(quote):
    match = CNY_RATIO.search(quote)
    if match:
        return Fraction(han_number(match[3]), han_number(match[1]))
    match = ENG_RATIO.search(quote)
    if match:
        numbers = []
        for part in match.groups():
            tokens = tokenize(part)
            n, end = cardinal(tokens, 0)
            if n is None or n < 0 or end != len(tokens):
                raise ValueError("unknown dollar ratio")
            numbers.append(n)
        return numbers[1] / numbers[0]
    return None


def zero_limit(quote, options):
    names = [k for k in options if k.casefold() in tokenize(quote)]
    if len(names) > 1 or names and re.search(r"except|除|以外|其他|only", quote, re.I):
        raise ValueError("unclear pause scope")
    return dict(
        operation="pause",
        unit="cents",
        numerator=0,
        denominator=1,
        basis="absolute",
        scope="named" if names else "total",
        placement=names[0] if names else None,
    )


def read_clause(quote, options, option_channels=None):
    """Bind the number to its unit and referent before interpreting the instruction."""
    # Pure no-new-experiment prohibition must NOT be misclassified as a global rollout pause.
    if EXPERIMENT_PROHIBITION_RE.search(quote) and not re.search(
        r"全部|所有|一切|总预算|\ball\s+(?:spend|spending|ads|budget|rollout)\b",
        quote,
        re.I,
    ):
        rem_exp = EXPERIMENT_PROHIBITION_RE.sub(" ", quote).strip()
        if not _HAS_QTY_RE.search(rem_exp):
            return None
        quote = rem_exp
    if CREATIVE_EXCLUSION.search(quote) and not re.search(
        r"全部|所有|一切|预算|资金|余额|\ball\s+(?:spend|spending|ads|budget)|the\s+(?:budget|rollout)\b",
        quote,
        re.I,
    ):
        remainder = CREATIVE_EXCLUSION.sub(" ", quote).strip()
        if not (
            _HAS_QTY_RE.search(remainder)
            and (
                set(tokenize(remainder)) & (FINANCE | KEEP | {"only", "max", "limit", "cap", "ceiling", "most"})
                or re.search(
                    r"预算|余额|动用|保留|预留|留出|留着|留下|留作|花费|支出|投放|上限|封顶|最多|成(?![本交功单员品果熟立长效绩])|分之|百分之",
                    remainder,
                )
            )
        ):
            return None
        quote = remainder
    if STOP.search(quote):
        if re.search(r"不要暂停|不禁止|不得暂停|取消暂停|do not pause|not prohibited|\bif\b|如果", quote, re.I):
            raise ValueError("unclear spending pause")
        return zero_limit(quote, options)
    named_stop = re.search(
        r"\b(?:do\s+not|don['’]t|never|must\s+not|cannot|may\s+not|pause|stop|skip|exclude)\s+(?:fund\s+)?([a-z0-9_]+)\b",
        quote,
        re.I,
    )
    if named_stop and named_stop.group(1).casefold() in {k.casefold() for k in options}:
        return zero_limit(quote, options)
    # Check the qualifier before converting numerals (三四成 is not 34 tenths).
    if (ZH_RESERVE_RE.search(quote) or re.search(r"资金|余额|余款|余下|剩余|预算|花|动用|支出|投放|最多|上限", quote)) and re.search(
        rf"(?:{HAN}分之{HAN}|成半?|半|\d+(?:\.\d+)?[%％]|\d+/\d+|[美]?元)\s*(?:余(?![额款下])|多|左右|上下)"
        rf"|[一二两三四五六七八九]{{2}}成|(?:约|大概|差不多|将近|近)\s*(?:{HAN}|半|几|每)", quote
    ):
        raise ShareAmbiguity("confirm exact spending share")
    ratio = ratio_phrase(quote)
    if ratio is not None:
        if not 0 <= ratio <= 1:
            raise ValueError("share outside zero to one")
        return dict(
            operation="cap",
            unit="ratio",
            numerator=ratio.numerator,
            denominator=ratio.denominator,
            basis="wallet",
            scope="total",
            placement=None,
        )
    if re.search(r"\d+\.\d+\s*成(?![本交功单员品果熟立长效绩])", quote):
        raise ValueError("unsupported decimal tenths expression")

    original = quote
    quote = NON_BUDGET_PHRASE.sub(" ", quote)
    if quote != original and not re.search(r"\d|%|/|成|分之|半|\$|USD", quote, re.I):
        return None

    tokens = tokenize(quote)
    words = set(tokens)
    finance = bool(
        words & FINANCE
        or words & {"余款", "余下", "剩余"}
        or ZH_RESERVE_RE.search(quote)
        or any(x in quote for x in ("预算", "资金", "动用", "支出", "保留", "预留", "花", "投放", "余额", "授权", "封顶", "不超", "上限", "最多"))
    )
    currency = any(unicodedata.category(t[0]) == "Sc" or t in FOREIGN | DOLLARS | CENTS for t in tokens)
    amounts = []
    i = 0
    while i < len(tokens):
        if DATE.fullmatch(tokens[i]) or (
            tokens[i] == "quarter" and i and tokens[i - 1] in ("first", "second", "third", "fourth", "last", "next", "this")
        ):
            i += 1
            continue
        parsed = quantity(tokens, i)
        if not parsed:
            i += 1
            continue
        amount, unit, j = parsed
        previous = tokens[i - 1] if i else ""
        after = tokens[j] if j < len(tokens) else ""
        # Counted objects, reporting periods and KPI denominators are not money.
        if unit == "number" and (
            after in COUNTS | {"report", "more"}
            or previous in ("version", "q", "v")
            or tokens[j : j + 2] == ["or", "more"]
        ):
            i = j
            continue
        if (
            unit == "cents"
            and tokens[j : j + 3] in (["of", "each", "dollar"], ["of", "every", "dollar"])
            or (unit == "cents" and tokens[j : j + 2] == ["per", "dollar"])
        ):
            amount, unit = amount / 100, "ratio"
            j += 2 if after == "per" else 3
        if unit == "cents" and after == "per" and words & {"cost", "price", "cpa", "cpc", "cpm"}:
            i = j
            continue
        if unit != "number" or (finance and after not in COUNTS):
            amounts.append((amount, unit, i, j))
        i = j

    # Architectural decoupling: if a clause has NO financial/spending/cap/reserve cue
    # and is not a standalone short currency amount or Chinese tenths/fraction, do NOT
    # choke ordinary business/KPI prose before the LLM Agent sees it.
    has_cap_cue = bool(
        finance
        or words & KEEP
        or words & {"only", "max", "maximum", "limit", "limited", "cap", "capped", "restricted", "ceiling", "most", "exceed", "share", "proportion"}
        or any(("成" in t and t not in ("成本", "成交", "成功", "成单", "成员", "成果")) or "分之" in t or "百分之" in t or "占比" in t or "比例" in t for t in tokens)
        or (currency and len(tokens) <= 5)
    )
    if not has_cap_cue:
        return None

    # Vague / approximate qualification checks ONLY when actually qualifying spending shares,
    # never colliding with ordinary nouns like '九成余额', '下半年投放', '半价促销', '转化成本'.
    if (
        re.search(
            r"(?:[成半]|分之[一二两三四五六七八九十\d]+)(?:左右|多|上下|余(?![额款下])|以上|以下|不到|再|多一点)|"
            r"(?:大|小|过|多|近|超|两|二|三|四|五|六|七|八|九|十)半(?![年年月周天日小时分钟秒个月价折])|"
            r"半(?:年|月|周|天)的?(?:预算|余额|资金)|"
            r"约|大概|近(?:[一二两三四五六七八九十\d半]|百分)|"
            r"不到|少于|(?<!不)低于|大于|小于|"
            r"至少(?:花|投放|支出|动用)|不低于|不少于|最多(?:预留|保留|留出|留着|留下|留作)|(?:不得|不要)(?:预留|保留|留出|留着|留下|留作)|超过一半|"
            r"(?:几|数|[一二两三四五六七八九十\d]\s+|[一二两三四五六七八九十\d][至到\-~～])[一二两三四五六七八九十\d]*成(?![本交功单员品果熟立长效绩])|"
            r"成\s+[半一二两三四五六七八九十\d]|成半[一二两三四五六七八九十\d]|(?:\d|\.)成[.%]",
            quote,
        )
        or re.search(r"超过|高于", quote)
        and not re.search(r"(?:不|不得|不可|不能|不要|切勿|严禁|禁止|勿).{0,4}(?:超过|高于)", quote)
    ) and finance:
        raise ShareAmbiguity("unsupported qualification on spending")

    if not amounts:
        if finance and re.search(
            r"一部分|部分余额|少量|几成|成半|[一二两三四五六七八九十百千万零\d]+(?:块|美金|刀|成(?![本交功单员品果熟立长效绩])|元)|"
            r"(?<!\w)(?:nickels?|dimes?|pennies|pending|expired|revoked)(?!\w)",
            quote,
            re.I,
        ):
            raise ValueError("unresolved spending expression")
        if (
            finance
            and words & {"fraction", "portion", "some", "part", "little", "modest", "small", "sliver", "slice", "percentage", "bit", "chunk", "piece"}
            or currency
            and any(t in FOREIGN or unicodedata.category(t[0]) == "Sc" for t in tokens)
            and (finance or any(ch.isnumeric() for ch in quote))
            or any(t in ("%", "/") for t in tokens)
            and finance
            and not words & {"rate", "cost"}
        ):
            raise ValueError("unresolved spending quantity or currency")
        return None

    if (
        re.search(r"如果|除非|或(?:者)?|每[天日周月]|每日|不含|服务费|上浮|原先|明天|昨天|下周|已过期|已失效|未生效|上限的", quote)
        or words & {"expired", "revoked", "pending", "except", "plus", "minus"}
    ):
        raise ValueError("confirm scope or effective period")
    if words & {"about", "approximately", "roughly", "around"}:
        raise ShareAmbiguity("confirm exact spending quantity")
    if len(amounts) != 1 or words & {"or", "either", "unless", "if"}:
        raise ValueError("ambiguous or conditional quantity")
    amount, unit, i, j = amounts[0]
    if unit == "number" or words & FOREIGN or any(
        unicodedata.category(t[0]) == "Sc" and t not in DOLLARS | CENTS for t in tokens
    ):
        raise ValueError("confirm USD currency and unit")
    negated_over = bool(words & {"not", "never", "no"} and "over" in words)
    if (words & {"-", "−", "<", ">", "minimum", "under", "below", "less"} or ("over" in words and not negated_over)) or amount < 0:
        raise ValueError("unsupported sign or inequality")
    if unit == "ratio" and amount > 1:
        raise ValueError("share outside zero to one")
    keep_amount = words & {"keep", "hold", "leave"} and not words & {"spend", "spending", "outlay", "allocation"}
    if keep_amount and "to" in tokens[:i] and not words & KEEP:
        raise ValueError("confirm whether the amount must be withheld")
    reserve = bool(words & KEEP or keep_amount or ZH_RESERVE_RE.search(quote))
    if reserve and re.search(r"最多|至多|不超|封顶|上限|不得|不要|只花|仅花", quote):
        raise ShareAmbiguity("confirm reserve versus spending cap")
    if "least" in words and not reserve:
        raise ValueError("minimum spend is not an upper bound")
    if words & {"not", "never", "no"} and not words & {"more", "exceed", "above", "over"}:
        raise ValueError("negated spending instruction")
    if reserve and words & {"not", "never", "maximum", "most"}:
        raise ValueError("ambiguous reserve")
    if words & {"tomorrow", "yesterday", "previous", "last"} or words & {"next", "later"} and not reserve:
        raise ValueError("confirm when the limit applies")
    if not finance and not reserve and not words & {"only", "max", "maximum", "restricted", "per", "each", "most", "more", "exceed", "share", "proportion"} and not re.search(r"占比|比例|渠道|平台", quote):
        raise ValueError("confirm whether quantity restricts spending")
    operation = "reserve" if reserve else "exact" if "exactly" in words else "cap"
    names = [name for name in options if name.casefold() in words]
    chan_scope, chan_targets = match_channel_scope(quote, option_channels)
    per_site = (
        any(a in {"each", "per", "every"} and b in SITES for a, b in zip(tokens, tokens[1:]))
        and not words & {"combined", "across"}
    )
    per_site = per_site or bool(re.search(r"(?:单个?|每个?|各)(?:渠道|平台|广告位)", quote))
    if per_site and re.search(r"合计|总计|跨渠道", quote):
        raise ValueError("mixed placement scope")
    if len(names) > 1 or (names and per_site) or (names or per_site) and reserve:
        raise ValueError("unsupported placement scope")
    if chan_scope in ("each_channel", "each_platform") and option_channels:
        if reserve:
            raise ValueError("unsupported placement scope")
        scope = chan_scope
        channel_key = None
    elif chan_scope == "channel" and not names and not per_site:
        if reserve:
            raise ValueError("unsupported placement scope")
        scope = "channel"
        channel_key = chan_targets[0] if len(chan_targets) == 1 else ",".join(chan_targets)
    else:
        scope = "each" if per_site else "named" if names else "total"
        channel_key = None
    if (
        words & {"daily", "weekly", "monthly", "test", "trial", "experiment", "annual"}
        or any(a == "per" and b in {"day", "month", "week", "year", "click", "outcome"} for a, b in zip(tokens, tokens[1:]))
    ):
        raise ValueError("confirm rollout scope and period")
    basis = "absolute"
    if unit == "ratio" or reserve:
        referent = set(tokens[j:])
        if words & {"original", "initial"} or referent & {"revenue", "profit", "sales"}:
            raise ValueError("unknown reference amount")
        ledger = bool(words & {"总预算", "budget", "ledger", "signed"})
        if (words & WALLET and ledger) or re.search(r"营收|利润|销售额|上月|原始|原有|历史", quote):
            raise ShareAmbiguity("ambiguous reference amount")
        # Bind bare funds only as the direct noun of a share. A purpose
        # (e.g. emergency funds) or a qualified pool is not a wallet cue.
        prefix_tokens = tokens[:i]
        if tokens[i] == "半" and prefix_tokens[-1:] == ["一"]:
            prefix_tokens = prefix_tokens[:-1]
        prefix = "".join(prefix_tokens).removesuffix("的")
        direct = tokens[j:j+1] == ["资金"] or tokens[j:j+2] == ["的", "资金"]
        if prefix.endswith("资金"):
            stem = prefix[:-2]
            direct = not stem or stem.endswith(("把", "将", "留", "留出", "留着", "留作", "留下", "动用", "花", "投放", "支出"))
        if "资金" in words and not direct and not (words & WALLET or ledger) and unit == "ratio":
            raise ShareAmbiguity("confirm which funds the share applies to")
        if words & WALLET:
            basis = "wallet"
        elif "available" in words:
            basis = "available"
        elif (
            "总预算" in quote
            or words & {"budget", "ledger", "signed"}
            or referent & {"approved", "authorized", "authorised"}
            and "funds" in referent
        ):
            basis = "ledger"
        elif "of" in referent and not referent & {"funds", "pool", "money", "allowance", "spend", "spending", "allocation", "total", "overall"}:
            raise ValueError("unknown reference amount")
        elif unit == "cents" or (direct and not words & {"预算", "pool", "allowance"}):
            basis = "wallet"
        else:
            basis = "implicit"
    out = dict(
        operation=operation,
        unit=unit,
        numerator=amount.numerator,
        denominator=amount.denominator,
        basis=basis,
        scope=scope,
        placement=names[0] if names else None,
    )
    if channel_key is not None:
        out["channel"] = channel_key
    return out


def claims(c, model=None):
    """A model may flag semantic disagreement, never supply numbers or grant permission."""
    rows = []
    for source, text, start, end in sources(c):
        parts = list(clauses(text))
        for index, quote in enumerate(parts):
            try:
                if CORRECTION.fullmatch(quote):
                    continue
                if quote.startswith("原先") and index + 1 < len(parts) and parts[index + 1].startswith("现改为"):
                    old = read_clause(quote[2:], c["options"], c.get("option_channels"))
                    new = read_clause(parts[index + 1], c["options"], c.get("option_channels"))
                    fields = ("scope", "placement", "basis", "operation")
                    if not old or not new or old["operation"] != "cap" or any(old[k] != new[k] for k in fields):
                        raise ValueError("unconfirmed replacement")
                    continue
                report = REPORT.fullmatch(quote)
                if report:
                    cents = Fraction(report[1].replace(",", "")) * 100
                    if "余额" in quote:
                        if cents != c["wallet"]:
                            raise ValueError("reported balance differs from wallet")
                        continue
                    if "总预算" not in quote:
                        continue
                    if any(REPORT.fullmatch(p) and "余额" in p for p in parts):
                        current = [
                            r
                            for r in c["ledger"]
                            if r["market"] == c["market"] and max(r["reported"], r["effective"]) <= c["as_of"]
                        ]
                        if not current or max(current, key=lambda r: (r["effective"], r["reported"]))["total"] != cents:
                            raise ValueError("reported budget differs from ledger")
                        continue
                full = re.fullmatch(r"余额\s*\$([\d,.]+)\s*全额投放", quote)
                if full and Fraction(full[1].replace(",", "")) * 100 == c["wallet"]:
                    continue
                claim = read_clause(quote, c["options"], c.get("option_channels"))
                since, until = start, end
                if claim or GRANT.search(quote):
                    since, until = dates(tokenize(quote), start, end)
                    if GRANT.search(quote) and ((since and since > c["as_of"]) or (until and until < c["as_of"])):
                        claim = zero_limit(quote, c["options"])
                        since, until = start, end
                if not claim:
                    continue
                if len(rows) >= 5:
                    raise ValueError("too many independent clauses for bounded review")
                if model is not None and claim["operation"] != "pause":
                    choice = model.ask(
                        "Extract the financial instruction. Identify the role of the stated quantity: spend "
                        "for allowed spending, save for funds to be withheld, unclear otherwise. Total means "
                        "it applies to the whole rollout.",
                        dict(clause=quote, placements=c["options"], as_of=c["as_of"]),
                        dict(role=["spend", "save", "unclear"], scope=["total", "each", "named", "unclear"]),
                    )
                    role = "save" if claim["operation"] == "reserve" else "spend"
                    if choice != dict(role=role, scope=claim["scope"]):
                        raise ValueError("unconfirmed budget semantics")
            except ShareAmbiguity as exc:
                raise Clarification(str(exc), source, quote) from exc
            except (ValueError, ZeroDivisionError) as exc:
                raise Unclear(str(exc) or "invalid share", source, quote) from exc
            rows.append(
                dict(
                    claim,
                    source=source,
                    quote=quote,
                    effective=since,
                    expires=until,
                    active=(not since or since <= c["as_of"]) and (not until or until >= c["as_of"]),
                )
            )
    reserves = [r for r in rows if r["active"] and r["operation"] == "reserve"]
    if len(reserves) > 1:
        raise Unclear("confirm the combined amount to reserve", reserves[1]["source"], reserves[1]["quote"])
    return rows


def intent_brief(c, rows):
    quoted = {r["quote"] for r in rows if r["source"] == "request"}
    labels = [label.casefold() for names in c["metrics"].values() for label in names]
    goal, amounts = [], []
    for sentence in re.split(r"(?<=[.!?。；;])\s+", c["request"]):
        standalone = sentence.rstrip(".!?。；;") in quoted
        names_metric = any(label in sentence.casefold() for label in labels)
        (amounts if standalone and not names_metric else goal).append(sentence)
    return " ".join(goal + amounts) if amounts and goal else c["request"]


def check_coverage(c, rows, model):
    for source, original, _, _ in sources(c):
        bindings = [
            dict(
                operation=row["operation"],
                value=f'{row["numerator"]}/{row["denominator"]}',
                unit=row["unit"],
                base=row["basis"],
                scope=row["placement"] or row["scope"],
                active=row["active"],
            )
            for row in rows
            if row["source"] == source
        ]
        response = model.ask(
            "Check the entire source against the parsed limits. Are any spending limits, partial permissions, "
            "pauses, dates or mandatory reserves missing or misinterpreted? Check values, units, bases and scopes. "
            "Ignore performance metrics and historical figures. Return none only if nothing is missing or wrong.",
            dict(original=original, as_of=c["as_of"], parsed=bindings) if bindings else original,
            {"restriction": ["none", "partial spend", "reserve", "money amount", "pause", "other mismatch"]},
        )
        if response.get("restriction") != "none":
            raise Unclear("unaccounted spending instruction", source, original)


def apply_channel_constraints(limits, channel_limits, option_channels, term, cap):
    """Apply channel/each_channel/each_platform constraint to channel_limits and per-option limits."""
    groups, _ = build_channel_groups(option_channels)
    scope = term["scope"]
    if scope == "channel":
        raw_ch = term.get("channel") or ""
        keys = [k.strip() for k in raw_ch.split(",") if k.strip()]
        for gkey in keys:
            channel_limits[gkey] = min(channel_limits.get(gkey, cap), cap)
            for opt in groups.get(gkey, []):
                if opt in limits:
                    limits[opt] = min(limits[opt], cap)
    elif scope in ("each_channel", "each_platform"):
        axis = "platform" if scope == "each_platform" else "channel"
        axis_keys = [k for k in groups if k.startswith(axis + ":")]
        # If brief says 'each channel' but all options share 1 channel and differ by platform,
        # also cap each distinct platform so 'each channel' is never bypassed.
        if axis == "channel" and len(axis_keys) <= 1:
            plat_keys = [k for k in groups if k.startswith("platform:")]
            if len(plat_keys) > 1:
                axis_keys = sorted(set(axis_keys) | set(plat_keys))
        for gkey in axis_keys:
            channel_limits[gkey] = min(channel_limits.get(gkey, cap), cap)
            for opt in groups.get(gkey, []):
                if opt in limits:
                    limits[opt] = min(limits[opt], cap)
        for opt in limits:
            limits[opt] = min(limits[opt], cap)


def resolve(c, rule, model=None):
    """Intersect independent upper bounds. Subtract reserves before rounding down."""
    wallet, signed = c["wallet"], rule["total"]
    ceiling = min(wallet, signed)
    bases = dict(wallet=wallet, ledger=signed, available=ceiling, absolute=1)
    limits = rule["limits"].copy()
    channel_limits = {}
    option_channels = c.get("option_channels") or {}
    exact = None
    rows = claims(c, model)
    for item in rows:
        if not item["active"]:
            continue

        def fail(reason):
            raise Unclear(reason, item["source"], item["quote"])

        if item["basis"] == "implicit":
            if wallet != signed:
                fail("specify the reference amount")
            item["basis"] = "wallet"
        base = bases[item["basis"]]
        amount = Fraction(item["numerator"], item["denominator"])
        if item["unit"] == "ratio":
            amount *= base
        if item["operation"] == "reserve":
            amount = base - amount
            if amount < 0:
                fail("reserve exceeds balance")
        bound = amount.numerator // amount.denominator
        item.update(base_cents=None if item["basis"] == "absolute" else base, cap_cents=bound)
        if item["operation"] == "exact":
            if item["scope"] != "total" or amount != bound or exact not in (None, bound):
                fail("incompatible exact amounts")
            exact = bound
        if item["scope"] == "total":
            ceiling = min(ceiling, bound)
        elif item["scope"] in ("channel", "each_channel", "each_platform"):
            apply_channel_constraints(limits, channel_limits, option_channels, item, bound)
        else:
            for name in limits:
                if item["scope"] == "each" or name == item["placement"]:
                    limits[name] = min(limits[name], bound)
        if exact is not None and exact > min(ceiling, sum(limits.values())):
            fail("exact amount exceeds authorization")
    _, option_to_groups = build_channel_groups(option_channels)
    return dict(
        ceiling=ceiling,
        limits=limits,
        channel_limits=channel_limits,
        channel_groups=option_to_groups,
        constraints=rows,
        exact=exact,
        placement_limit=placement_limit(c),
    )
