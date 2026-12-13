"""Additional synthetic guardrail and report tests, independent of development labels."""
import unittest
import source  # initialize guardrail imports
import funding
import audit
from analysis_tools import feasibility
from grounding import compose, copy_issue, describe_pair, disposition, evidence_choices, price_terms, test_summary as summary


def finance(q):
    wallet = 11001
    ledger = dict(market="m", reported="2025", effective="2025", ref="a", limits={"north": 20000},
                  total=20000, max_return_pct=5)
    return dict(wallet=wallet, market="m", as_of="2026", ledger=[ledger], options=["north"],
                request=funding.directions(q, wallet))


class BudgetTests(unittest.TestCase):
    def test_exact_shares(self):
        for q, bound in [("先存留资金的四成", 6600), ("把三分之二的资金存起来", 3667),
                         ("最多花资金的五分之二", 4400), ("保留资金的一半", 5500),
                         ("动用四成总预算", 8000), ("最多花三成余额；最多花$12", 1200),
                         ("花资金的百分之二十五", 2750), ("花三成半余额", 3850)]:
            with self.subTest(q=q):
                self.assertEqual(audit.authorization(finance(q))["ceiling"], bound)

    def test_ambiguous_holds(self):
        for q in ("最多存留三成资金", "不要存留一半资金", "先预留三成左右资金", "最多花余额的40%余", "动用三分之一多余款", "保留两成总预算余额",
                  "预留一半项目资金", "大约用一半余款", "花余额的三四成", "最多花一半余", "预留一半多余额"):
            with self.subTest(q=q):
                c = finance(q)
                rule, note = funding.build_authorization_opinion(c, {}, {"budget_kind": "cap"})
                self.assertEqual(rule["status"], "clarify")
                self.assertEqual(rule["ceiling"], 0)
                self.assertIn(q, note["unclear"]["quote"])
                self.assertTrue(funding.independent_compare(c, {}, {"funds": {"north": 1}}))
                self.assertTrue(audit.compare(c, {}, {}))


def metric(k, p, risk):
    return dict(delivery_id=k, ad_variant_id=k+"Ad", scope={"scope_id":"n"}, region="North",
                primary=dict(name="net_value", value=p, status="confirmed"),
                secondary=dict(name="complaints", value=risk, status="confirmed"))


class ReportingTests(unittest.TestCase):
    def test_direction_and_booking(self):
        a, b = metric("X", 9, 3), metric("Y", 12, 5)
        facts = evidence_choices([dict(metric=a, issues=[]), dict(metric=b, issues=["secondary fails"])], {"X": 719}, [])
        self.assertIn("Book USD 7.19 on XAd", facts["X_vs_Y"])
        self.assertIn("net_value lower than Y", facts["X_vs_Y"])
        self.assertIn("complaints higher than X", describe_pair(b, a))
        b["secondary"]["status"] = "pending"
        self.assertNotIn("complaints", describe_pair(a, b))
        b["primary"]["value"] = 9
        self.assertIn("equal to", describe_pair(a, b))
        self.assertNotIn("Book", str(evidence_choices([], {}, ["uncertain"])))

    def test_prices(self):
        case = {"question": "Try $9.25 per arm plus $3 setup", "as_of": "2025-03-01"}
        for room, expected in ((21.5, "possible"), (21.49, "defer"), (35, "possible")):
            cost = price_terms(feasibility(case, [], room), room, "")
            self.assertEqual(cost["estimated_cost_usd"], 21.5)
            self.assertEqual(disposition(cost), expected)
            self.assertEqual("Shortfall" in summary(cost), room < 21.5)
        under = price_terms(cost, 35, "Testing allowance: USD 19.51")
        self.assertEqual(under["shortfall_usd"], 1.99)
        self.assertEqual(under["affordable_per_arm_usd"], 8.25)
        self.assertEqual(disposition(dict(cost, fits_deadline=False)), "defer")
        self.assertEqual(disposition(dict(cost, enough_people=False)), "defer")
        self.assertEqual(disposition({}), "unpriced")

    def test_repair_only_disputed_fields(self):
        class Writer:
            agentic_llm_used = True
            def ask_json(self, **kw):
                if kw["role"] == "creative_rationale_agent":
                    return dict(lead_evidence="approved", test_status="possible", edit="first")
                assert kw["schema"]["required"] == ["test_status"]
                return dict(test_status="defer")
        trace = {}
        choice = compose(Writer(), {"approved":"valid"}, {}, {"fits_budget":False}, {"first":"crop"}, trace)
        self.assertEqual(choice, dict(lead_evidence="approved", test_status="defer", edit="first"))
        self.assertEqual(len(trace["attempts"]), 2)
        self.assertIn("test_status", trace["attempts"][0]["rejected"])

    def test_failure_does_not_announce_bookings(self):
        import tempfile
        from pathlib import Path
        import main
        from test_clean_candidate import _make_req, _build_synthetic_dataset
        with tempfile.TemporaryDirectory() as root:
            q = _make_req("synthetic_hold", "Allocate the balance and propose a test.")
            _build_synthetic_dataset(Path(root), [q])
            db = source.Sample(data_dir=Path(root))
            try:
                row, _ = main._build_safe_fallback_result(db, q, "simulated")
                self.assertFalse(row["allocations_json"])
                self.assertEqual(row["unallocated_budget_usd"], float(q["budget_usd"]))
                self.assertIn("Hold all funds", row["rationale"])
                self.assertFalse(row["creative_recommendations_json"])
                self.assertFalse(any(t["status"] == "proposed" for t in row["comparisons_json"]))
            finally:
                db.close()

    def test_new_line(self):
        self.assertTrue(copy_issue("Expect a 17% rise.", "Retain this offer."))
        self.assertTrue(copy_issue("Spend all funds.", "Learn the steps."))
        self.assertFalse(copy_issue("Review your cart before payment.", "Open the cart and check payment."))


if __name__ == "__main__":
    unittest.main(verbosity=2)
