"""Scoped read-only 8-table SQLite adapter with strict as_of cutoff isolation.

100% standalone & portable: zero hardcoded host absolute paths and zero imports
from parent repository directories. Supports arbitrary requests CSVs via
--requests / data_dir / CLEAN_AGENT_DATA / UNIFIED_AGENT_DATA.
"""
import csv
import json
import os
from pathlib import Path
import sqlite3
import sys


class _MissingListDict(dict):
    def __missing__(self, key):
        return []


PACKAGE_DIR = Path(__file__).resolve().parent
GUARDRAILS_DIR = PACKAGE_DIR / "guardrails"

for _p in (str(PACKAGE_DIR), str(GUARDRAILS_DIR)):
    if _p in sys.path:
        sys.path.remove(_p)
sys.path[:0] = [str(PACKAGE_DIR), str(GUARDRAILS_DIR)]

from evidence import Catalog  # noqa: E402
from policy import isolate  # noqa: E402


def _find_dataset_upward(start: Path) -> Path | None:
    for parent in (start, *start.parents):
        cand = parent / "dataset"
        if (cand / "case_scopes.sqlite").is_file():
            return cand.resolve()
    return None


def resolve_data_dir(explicit: str | Path | None = None, requests_path: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).resolve(strict=True)
    for env_key in ("CLEAN_AGENT_DATA", "UNIFIED_AGENT_DATA"):
        if os.environ.get(env_key):
            return Path(os.environ[env_key]).resolve(strict=True)
    if requests_path is not None:
        rp = Path(requests_path).resolve()
        if (rp.parent / "case_scopes.sqlite").is_file():
            return rp.parent
    found = _find_dataset_upward(PACKAGE_DIR) or _find_dataset_upward(Path.cwd())
    if found is not None:
        return found
    raise FileNotFoundError(
        "Dataset directory not found. Set CLEAN_AGENT_DATA (or pass --data-dir) pointing to the dataset folder."
    )


DATA: Path | None = None


def get_data_dir() -> Path:
    """Return the active dataset directory (honoring explicit --data-dir or env override)."""
    for env_key in ("CLEAN_AGENT_DATA", "UNIFIED_AGENT_DATA"):
        if os.environ.get(env_key):
            return Path(os.environ[env_key]).resolve(strict=True)
    if DATA is not None and DATA.is_dir():
        return DATA
    return refresh_data_dir()


def refresh_data_dir(explicit: str | Path | None = None, requests_path: str | Path | None = None) -> Path:
    global DATA
    DATA = resolve_data_dir(explicit=explicit, requests_path=requests_path)
    return DATA


def load_csv_rows(csv_path: str | Path) -> list[dict]:
    p = Path(csv_path).resolve(strict=True)
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def rows(filename: str, data_dir: Path | None = None) -> list[dict]:
    d = data_dir or refresh_data_dir()
    return load_csv_rows(d / filename)


def requests(
    requests_path: str | Path | None = None,
    *,
    data_dir: Path | None = None,
    expected_count: int | None = None,
) -> list[dict]:
    if requests_path is not None:
        batch = load_csv_rows(requests_path)
    else:
        d = data_dir or refresh_data_dir()
        batch = load_csv_rows(d / "sample_marketing_requests.csv")
    if len({x["case_id"] for x in batch}) != len(batch):
        raise ValueError("duplicate case_id in requests CSV")
    if expected_count is not None and len(batch) != expected_count:
        raise ValueError(f"request roster changed: expected {expected_count}, got {len(batch)}")
    return batch


class Sample(Catalog):
    """Read-only 8-table SQLite catalog with strict as_of cutoff enforcement."""

    def __init__(
        self,
        *,
        data_dir: str | Path | None = None,
        requests_path: str | Path | None = None,
        expected_count: int | None = None,
    ):
        resolved_dir = refresh_data_dir(explicit=data_dir, requests_path=requests_path)
        self.data_dir = resolved_dir
        self.requests_path = (
            Path(requests_path).resolve(strict=True)
            if requests_path is not None
            else (resolved_dir / "sample_marketing_requests.csv").resolve(strict=True)
        )
        self.batch = requests(self.requests_path, data_dir=resolved_dir, expected_count=expected_count)
        self.roster = {x["case_id"]: x for x in self.batch}
        self.briefs: dict[str, str] = {}
        for path in sorted((resolved_dir / "campaign_briefs").glob("*.md")):
            body = path.read_text(encoding="utf-8-sig")
            cid = next(line.split("`")[1] for line in body.splitlines() if "Campaign ID" in line)
            if cid in self.briefs:
                raise ValueError(f"duplicate campaign brief {cid}")
            self.briefs[cid] = body

        self.db = sqlite3.connect(":memory:", uri=True)
        self.db.row_factory = sqlite3.Row
        self.tables = ("outcome_reports", "secondary_reports", "ab_tests", "video_segment_metrics")
        for table in (*self.tables, "case_scopes", "ads", "ad_limits", "delivery_report"):
            uri = (resolved_dir / f"{table}.sqlite").as_uri() + "?mode=ro&immutable=1"
            self.db.execute(f"ATTACH DATABASE ? AS db_{table}", (uri,))
        self.db.execute("PRAGMA query_only=ON")

        directions_file = resolved_dir / "directions.json"
        if directions_file.is_file():
            self.extra_directions = json.loads(directions_file.read_text(encoding="utf-8"))
        else:
            self.extra_directions = {}

    def retrieve(self, q: dict, *, allow_custom_request: bool = False) -> dict:
        if not allow_custom_request and self.roster.get(q["case_id"]) != q:
            raise ValueError(f"not a registered request: {q.get('case_id')}")

        def index(table: str, key: str, predicate: str):
            out = {}
            for row in self.db.execute(f"SELECT * FROM {table} WHERE {predicate} ORDER BY rowid", q):
                out.setdefault(row[key], []).append(dict(row))
            return _MissingListDict(out)

        self.scopes = index("case_scopes", "case_id", "case_id=:case_id")
        within = "scope_id IN (SELECT scope_id FROM case_scopes WHERE case_id=:case_id)"
        delivered = f"{within} AND delivery_date<=:as_of"
        self.deliveries = index("delivery_report", "scope_id", delivered)
        self.limits = index(
            "ad_limits",
            "scope_id",
            f"{within} AND reported_on<=:as_of AND effective_on<=:as_of",
        )
        self.ads = index(
            "ads",
            "ad_id",
            f"""campaign_id=:campaign_id AND
                (ad_id IN (SELECT ad_id FROM delivery_report WHERE {delivered})
                 OR (ad_source='peer' AND instr(:question,brand)>0))""",
        )
        self.reports = {
            t: index(
                t,
                "delivery_id",
                f"""reported_on<=:as_of AND delivery_id IN
                    (SELECT delivery_id FROM delivery_report WHERE {delivered})""",
            )
            for t in self.tables
        }
        case = super().retrieve(q)
        if q["case_id"] in self.extra_directions:
            case["notes"] = list(self.extra_directions[q["case_id"]])
        elif "notes" in q and isinstance(q["notes"], list):
            case["notes"] = list(q["notes"])
        else:
            case.setdefault("notes", [])
        case, flags = isolate(case)
        if flags:
            raise ValueError(f"quarantined fields detected: {flags}")
        return case

    def close(self):
        if getattr(self, "db", None) is not None:
            self.db.close()
            self.db = None
