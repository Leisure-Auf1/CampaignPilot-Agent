"""Clean-room unit tests for v6 evaluate.py runtime crash fixes."""
from decimal import Decimal
from pathlib import Path
import sys
import unittest

PKG_DIR = Path(__file__).resolve().parent
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

from analysis_tools import candidate
import evaluate
import report


def _make_case_and_output(
    *,
    objective: str = "net_value",
    outcome_value_usd="",
    incentive_cost_usd="",
    spend_usd: float = 40.12,
    count: int | None = 3,
    outcome_reports: list[dict] | None = None,
    secondary_reports: list[dict] | None = None,
    limits: list[dict] | None = None,
    question: str = "Allocate budget based on settled outcomes.",
):
    q = {
        "case_id": "case_v6_test",
        "campaign_id": "camp_v6",
        "as_of": "2026-10-15",
        "decision_deadline": "2026-10-20",
        "budget_usd": "1000",
        "objective": objective,
        "success_event": "verified_orders",
        "outcome_value_usd": outcome_value_usd,
        "incentive_cost_usd": incentive_cost_usd,
        "secondary_metric": "refund_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": "5.0",
        "question": question,
    }
    if outcome_reports is None:
        outcome_reports = [
            {
                "report_id": "out_1",
                "delivery_id": "del_1",
                "stage": "outcome",
                "event": "verified_orders",
                "count": count,
                "reported_on": "2026-10-10",
                "settles_on": "2026-10-12",
                "measurement_definition": "standard",
            }
        ]
    if secondary_reports is None:
        secondary_reports = [
            {
                "report_id": "sec_1",
                "delivery_id": "del_1",
                "metric": "refund_rate",
                "numerator": 1,
                "denominator": 100,
                "window_days": 7,
                "reported_on": "2026-10-10",
                "settles_on": "2026-10-12",
            }
        ]
    if limits is None:
        limits = []

    # Replicate evidence.Catalog.retrieve selection
    final = [x for x in outcome_reports if x["stage"] == "outcome"]
    if "signed seven-day reconciliation" in question.lower():
        final = [x for x in final if "signed seven-day" in (x.get("measurement_definition") or "").lower()]
    matches_y = [x for x in final if x["event"] == q["success_event"]]
    outcome = sorted(matches_y, key=lambda x: x["reported_on"])[-1] if matches_y else None
    matches_g = [x for x in secondary_reports if x["metric"] == q["secondary_metric"]]
    guard = sorted(matches_g, key=lambda x: x["reported_on"])[-1] if matches_g else None

    def _status(rep, field):
        if not rep:
            return "unavailable"
        if rep[field] is None:
            return "pending"
        if (rep["settles_on"] or "") > q["as_of"]:
            return "partial_window"
        if rep.get("denominator", 1) in (0, None):
            return "unavailable"
        return "confirmed"

    rec = {
        "delivery": {
            "delivery_id": "del_1",
            "scope_id": "scope_1",
            "ad_id": "ad_1",
            "delivery_date": "2026-10-01",
            "spend_usd": spend_usd,
        },
        "scope": {
            "scope_id": "scope_1",
            "case_id": "case_v6_test",
            "country": "US",
            "region": "West",
            "audience": "All",
            "platform": "Meta",
            "channel": "Social",
            "language": "en",
            "device": "mobile",
            "eligible": 1,
            "max_spend_usd": 1000.0,
        },
        "ad": {
            "ad_id": "ad_1",
            "campaign_id": "camp_v6",
            "ad_source": "campaign",
            "brand": "Acme",
            "ad_copy": "Try Acme today.",
            "cta": "Shop",
            "media_path": "media/ad_1.png",
        },
        "history": {
            "outcome_reports": outcome_reports,
            "secondary_reports": secondary_reports,
            "ab_tests": [],
            "video_segment_metrics": [],
        },
        "eligible": True,
        "limits": limits,
        "outcome": outcome,
        "secondary": guard,
        "outcome_status": _status(outcome, "count"),
        "secondary_status": _status(guard, "numerator"),
    }
    case = {
        "request": q,
        "brief": "# Brief `camp_v6`",
        "scopes": [rec["scope"]],
        "records": [rec],
        "peers": [],
        "inspirations": [],
        "notes": [],
    }
    opt = candidate(q, rec)
    state = {
        "case": case,
        "request": q,
        "options": [opt],
        "tests": [],
        "draft": {"funds": {}},
        "findings": [],
        "released": {"decision": "recommend"},
        "opinion": {},
        "intent": {},
    }
    out = report.render(state, client=None)
    return case, out


class TestV6EvaluateFixes(unittest.TestCase):
    def test_net_value_blank_outcome_value_no_contribution_is_unavailable(self):
        for blank in ("", "   ", None):
            case, out = _make_case_and_output(
                objective="net_value",
                outcome_value_usd=blank,
                incentive_cost_usd="",
            )
            evaluate.check(case, out)
            m = out["decision_metrics_json"][0]
            self.assertEqual(m["primary"]["status"], "unavailable")
            self.assertIsNone(m["primary"]["value"])

    def test_net_value_blank_outcome_value_quoted_in_limit_terms(self):
        limits = [
            {
                "limit_id": "lim_1",
                "scope_id": "scope_1",
                "ad_id": "ad_1",
                "effective_on": "2026-10-05",
                "reported_on": "2026-10-05",
                "max_spend_usd": 500.0,
                "remaining_capacity": None,
                "reason": "Approved; contribution is $25.50 per order.",
            }
        ]
        case, out = _make_case_and_output(
            objective="net_value",
            outcome_value_usd="",
            incentive_cost_usd="1.50",
            spend_usd=40.12,
            count=3,
            limits=limits,
        )
        evaluate.check(case, out)
        m = out["decision_metrics_json"][0]
        self.assertAlmostEqual(m["primary"]["value"], float((Decimal("25.50") - Decimal("1.50")) * 3 - Decimal("40.12")))

    def test_net_value_blank_outcome_value_quoted_in_question(self):
        case, out = _make_case_and_output(
            objective="net_value",
            outcome_value_usd="",
            incentive_cost_usd="",
            spend_usd=50.0,
            count=4,
            question="Use $30.25 per order for ad_1 when ranking.",
        )
        evaluate.check(case, out)
        m = out["decision_metrics_json"][0]
        self.assertAlmostEqual(m["primary"]["value"], 71.0)

    def test_net_value_decimal_float_drift_does_not_fail(self):
        # IEEE-754 float: (19.99 - 2.50) * 3 - 40.12 == 12.350000000000009 != Decimal 12.35
        case, out = _make_case_and_output(
            objective="net_value",
            outcome_value_usd="19.99",
            incentive_cost_usd="2.50",
            spend_usd=40.12,
            count=3,
        )
        evaluate.check(case, out)
        self.assertAlmostEqual(out["decision_metrics_json"][0]["primary"]["value"], 12.35)

    def test_cost_per_outcome_valid_and_zero_denominator(self):
        case_ok, out_ok = _make_case_and_output(
            objective="cost_per_outcome",
            spend_usd=100.0,
            count=7,
        )
        evaluate.check(case_ok, out_ok)
        self.assertAlmostEqual(out_ok["decision_metrics_json"][0]["primary"]["value"], float(Decimal("100.0") / 7))

        case_zero, out_zero = _make_case_and_output(
            objective="cost_per_outcome",
            spend_usd=100.0,
            count=0,
        )
        evaluate.check(case_zero, out_zero)
        self.assertIsNone(out_zero["decision_metrics_json"][0]["primary"]["value"])

    def test_max_confirmed_outcomes_objective(self):
        case, out = _make_case_and_output(
            objective="max_confirmed_outcomes",
            spend_usd=250.0,
            count=14,
        )
        evaluate.check(case, out)
        self.assertEqual(out["decision_metrics_json"][0]["primary"]["value"], 14.0)

    def test_missing_empty_reports_before_as_of(self):
        case, out = _make_case_and_output(
            objective="cost_per_outcome",
            outcome_reports=[],
            secondary_reports=[],
        )
        evaluate.check(case, out)
        m = out["decision_metrics_json"][0]
        self.assertEqual(m["primary"]["status"], "unavailable")
        self.assertEqual(m["secondary"]["status"], "unavailable")

    def test_latest_report_tie_breaking_same_reported_on_date(self):
        # Two reports on the exact same reported_on date: evidence.snapshot picks the LAST one.
        outcome_reports = [
            {
                "report_id": "out_early_same_day",
                "delivery_id": "del_1",
                "stage": "outcome",
                "event": "verified_orders",
                "count": 5,
                "reported_on": "2026-10-12",
                "settles_on": "2026-10-12",
                "measurement_definition": "standard",
            },
            {
                "report_id": "out_revised_same_day",
                "delivery_id": "del_1",
                "stage": "outcome",
                "event": "verified_orders",
                "count": 8,
                "reported_on": "2026-10-12",
                "settles_on": "2026-10-12",
                "measurement_definition": "standard",
            },
        ]
        secondary_reports = [
            {
                "report_id": "sec_early_same_day",
                "delivery_id": "del_1",
                "metric": "refund_rate",
                "numerator": 2,
                "denominator": 100,
                "window_days": 7,
                "reported_on": "2026-10-12",
                "settles_on": "2026-10-12",
            },
            {
                "report_id": "sec_revised_same_day",
                "delivery_id": "del_1",
                "metric": "refund_rate",
                "numerator": 1,
                "denominator": 100,
                "window_days": 7,
                "reported_on": "2026-10-12",
                "settles_on": "2026-10-12",
            },
        ]
        case, out = _make_case_and_output(
            objective="cost_per_outcome",
            spend_usd=80.0,
            outcome_reports=outcome_reports,
            secondary_reports=secondary_reports,
        )
        evaluate.check(case, out)
        m = out["decision_metrics_json"][0]
        self.assertEqual(m["primary"]["report_id"], "out_revised_same_day")
        self.assertEqual(m["secondary"]["report_id"], "sec_revised_same_day")
        self.assertEqual(m["qualifying_outcomes"], 8)

    def test_latest_report_signed_seven_day_reconciliation_filter(self):
        outcome_reports = [
            {
                "report_id": "out_signed",
                "delivery_id": "del_1",
                "stage": "outcome",
                "event": "verified_orders",
                "count": 6,
                "reported_on": "2026-10-10",
                "settles_on": "2026-10-12",
                "measurement_definition": "signed seven-day reconciliation",
            },
            {
                "report_id": "out_unsigned_later",
                "delivery_id": "del_1",
                "stage": "outcome",
                "event": "verified_orders",
                "count": 9,
                "reported_on": "2026-10-14",
                "settles_on": "2026-10-14",
                "measurement_definition": "preliminary estimate",
            },
        ]
        case, out = _make_case_and_output(
            objective="max_confirmed_outcomes",
            outcome_reports=outcome_reports,
            question="Use only the signed seven-day reconciliation for outcomes.",
        )
        evaluate.check(case, out)
        self.assertEqual(out["decision_metrics_json"][0]["primary"]["report_id"], "out_signed")

    def test_tampered_objective_value_still_rejected(self):
        case, out = _make_case_and_output(
            objective="net_value",
            outcome_value_usd="20.00",
            incentive_cost_usd="2.00",
            spend_usd=40.00,
            count=3,
        )
        evaluate.check(case, out)
        out["decision_metrics_json"][0]["primary"]["value"] = 999.0
        with self.assertRaisesRegex(ValueError, "objective calculation"):
            evaluate.check(case, out)


if __name__ == "__main__":
    unittest.main()
