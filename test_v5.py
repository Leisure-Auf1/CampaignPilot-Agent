"""Clean-room v5 unit & 8-table SQLite integration tests for:
- Defect A: Per-channel budget / proportion caps & separation from global caps across all layers.
- Defect B: Strict prohibition of new proposed experiments (EN + ZH) with historical preservation.
"""
from pathlib import Path
import sqlite3
import tempfile
import unittest

import source  # noqa: F401 - initializes package & guardrails sys.path
import audit
import budget as v2_budget
import decision_agent
import funding
from llm_runtime import ToolsOnlyClient
from test_clean_candidate import _build_synthetic_dataset, _create_sqlite, _make_req


def _build_multi_channel_sqlite(root: Path, reqs: list[dict], *, with_ab_test: bool = False) -> None:
    """Create a realistic 8-table SQLite dataset with 2 Meta deliveries + 1 Google Search delivery."""
    _build_synthetic_dataset(root, reqs)
    (root / "campaign_briefs/synth_600.md").write_text(
        "# Synth 1000\n\n- **Campaign ID** `camp_600`\n\n## Budget\n\n- **Total budget** USD 1000.\n",
        encoding="utf-8",
    )

    ads_rows, scope_rows, limit_rows, delivery_rows, outcome_rows, secondary_rows, ab_rows, video_rows = (
        [], [], [], [], [], [], [], []
    )
    for q in reqs:
        cid = q["case_id"]
        camp = q["campaign_id"]
        # Two Meta scopes (different regions) + one Google Search scope
        scope_rows.append((f"{cid}_sc_m1", cid, "US", "East", "Adults", "Meta", "paid_social", "en", "mobile", 1, 1000.0))
        scope_rows.append((f"{cid}_sc_m2", cid, "US", "West", "Adults", "Meta", "paid_social", "en", "mobile", 1, 1000.0))
        scope_rows.append((f"{cid}_sc_g1", cid, "US", "National", "Adults", "Google", "search", "en", "desktop", 1, 1000.0))
        for ad_id, copy_txt in [
            (f"{cid}_ad_m1", "Shop durable running shoes today."),
            (f"{cid}_ad_m2", "Order lightweight running shoes now."),
            (f"{cid}_ad_g1", "Compare top running shoes online."),
        ]:
            ads_rows.append((ad_id, camp, "campaign", "RunCo", copy_txt, "Shop Now", "media/synth/chagee_1cup.jpg"))

        # Deliveries: Meta 1 highest yield (30/100=0.30), Meta 2 second (25/100=0.25), Google third (20/100=0.20)
        specs = [
            (f"{cid}_dlv_m1", f"{cid}_sc_m1", f"{cid}_ad_m1", 100.0, 30, 1, 100),
            (f"{cid}_dlv_m2", f"{cid}_sc_m2", f"{cid}_ad_m2", 100.0, 25, 1, 100),
            (f"{cid}_dlv_g1", f"{cid}_sc_g1", f"{cid}_ad_g1", 100.0, 20, 1, 100),
        ]
        for dlv_id, sc_id, ad_id, spend, outcomes, sec_num, sec_den in specs:
            limit_rows.append((f"lim_{dlv_id}", sc_id, ad_id, "2026-06-01", "2026-06-02", 1000.0, None, "active limit"))
            delivery_rows.append((dlv_id, sc_id, ad_id, "2026-06-01", spend))
            outcome_rows.append((f"out_{dlv_id}", dlv_id, "outcome", q["success_event"], outcomes, "2026-06-03", "2026-06-04", "settled"))
            secondary_rows.append((f"sec_{dlv_id}", dlv_id, q["secondary_metric"], sec_num, sec_den, 7, "2026-06-03", "2026-06-04"))
        if with_ab_test:
            ab_rows.append((f"cmp_{cid}", "arm_a", f"{cid}_dlv_m1", "disjoint assignment", "headline", "audience,offer", "2026-06-04"))
            ab_rows.append((f"cmp_{cid}", "arm_b", f"{cid}_dlv_m2", "disjoint assignment", "headline", "audience,offer", "2026-06-04"))

    _create_sqlite(root / "case_scopes.sqlite", "CREATE TABLE case_scopes (scope_id TEXT, case_id TEXT, country TEXT, region TEXT, audience TEXT, platform TEXT, channel TEXT, language TEXT, device TEXT, eligible INTEGER, max_spend_usd REAL)", ["scope_id", "case_id", "country", "region", "audience", "platform", "channel", "language", "device", "eligible", "max_spend_usd"], scope_rows)
    _create_sqlite(root / "ads.sqlite", "CREATE TABLE ads (ad_id TEXT, campaign_id TEXT, ad_source TEXT, brand TEXT, ad_copy TEXT, cta TEXT, media_path TEXT)", ["ad_id", "campaign_id", "ad_source", "brand", "ad_copy", "cta", "media_path"], ads_rows)
    _create_sqlite(root / "ad_limits.sqlite", "CREATE TABLE ad_limits (limit_id TEXT, scope_id TEXT, ad_id TEXT, effective_on TEXT, reported_on TEXT, max_spend_usd REAL, remaining_capacity INTEGER, reason TEXT)", ["limit_id", "scope_id", "ad_id", "effective_on", "reported_on", "max_spend_usd", "remaining_capacity", "reason"], limit_rows)
    _create_sqlite(root / "delivery_report.sqlite", "CREATE TABLE delivery_report (delivery_id TEXT, scope_id TEXT, ad_id TEXT, delivery_date TEXT, spend_usd REAL)", ["delivery_id", "scope_id", "ad_id", "delivery_date", "spend_usd"], delivery_rows)
    _create_sqlite(root / "outcome_reports.sqlite", "CREATE TABLE outcome_reports (report_id TEXT, delivery_id TEXT, stage TEXT, event TEXT, count INTEGER, reported_on TEXT, settles_on TEXT, measurement_definition TEXT)", ["report_id", "delivery_id", "stage", "event", "count", "reported_on", "settles_on", "measurement_definition"], outcome_rows)
    _create_sqlite(root / "secondary_reports.sqlite", "CREATE TABLE secondary_reports (report_id TEXT, delivery_id TEXT, metric TEXT, numerator INTEGER, denominator INTEGER, window_days INTEGER, reported_on TEXT, settles_on TEXT)", ["report_id", "delivery_id", "metric", "numerator", "denominator", "window_days", "reported_on", "settles_on"], secondary_rows)
    _create_sqlite(root / "ab_tests.sqlite", "CREATE TABLE ab_tests (comparison_id TEXT, arm_id TEXT, delivery_id TEXT, assignment_method TEXT, changed_element TEXT, held_fixed TEXT, reported_on TEXT)", ["comparison_id", "arm_id", "delivery_id", "assignment_method", "changed_element", "held_fixed", "reported_on"], ab_rows)
    _create_sqlite(root / "video_segment_metrics.sqlite", "CREATE TABLE video_segment_metrics (segment_report_id TEXT, delivery_id TEXT, segment_start_ms INTEGER, segment_end_ms INTEGER, playbacks_at_start INTEGER, cta_clicks INTEGER, reported_on TEXT)", ["segment_report_id", "delivery_id", "segment_start_ms", "segment_end_ms", "playbacks_at_start", "cta_clicks", "reported_on"], video_rows)


class ChannelCapAndSeparationTests(unittest.TestCase):
    def _run_case(self, question: str, budget_usd: str = "1000"):
        with tempfile.TemporaryDirectory() as root:
            q = _make_req("v5_chan", question)
            q["budget_usd"] = budget_usd
            _build_multi_channel_sqlite(Path(root), [q])
            db = source.Sample(data_dir=Path(root))
            try:
                app = decision_agent.build_graph(db, ToolsOnlyClient())
                return app.invoke({"request": q})
            finally:
                db.close()

    def test_en_per_channel_fixed_cap_aggregates_across_deliveries(self):
        s = self._run_case("Allocate the $1,000 budget. Cap Meta at $300.")
        self.assertEqual(s["findings"], [])
        self.assertEqual(s["opinion"]["ceiling"], 100000)
        self.assertEqual(s["opinion"]["channel_limits"].get("platform:meta"), 30000)
        allocs = s["result"]["allocations_json"]
        meta_spend = sum(a["allocation_usd"] for a in allocs if "_sc_m" in a["scope"]["scope_id"])
        google_spend = sum(a["allocation_usd"] for a in allocs if "_sc_g" in a["scope"]["scope_id"])
        self.assertAlmostEqual(meta_spend, 300.0, places=2)
        self.assertAlmostEqual(google_spend, 700.0, places=2)
        self.assertAlmostEqual(s["result"]["unallocated_budget_usd"], 0.0, places=2)

    def test_en_combined_global_and_channel_cap_no_conflation(self):
        s = self._run_case("Spend at most $800 total, and cap Meta at $300.")
        self.assertEqual(s["findings"], [])
        self.assertEqual(s["opinion"]["ceiling"], 80000)
        self.assertEqual(s["opinion"]["channel_limits"].get("platform:meta"), 30000)
        allocs = s["result"]["allocations_json"]
        meta_spend = sum(a["allocation_usd"] for a in allocs if "_sc_m" in a["scope"]["scope_id"])
        google_spend = sum(a["allocation_usd"] for a in allocs if "_sc_g" in a["scope"]["scope_id"])
        self.assertAlmostEqual(meta_spend, 300.0, places=2)
        self.assertAlmostEqual(google_spend, 500.0, places=2)
        self.assertAlmostEqual(s["result"]["unallocated_budget_usd"], 200.0, places=2)

    def test_en_proportion_cap_and_each_channel_cap(self):
        s = self._run_case("No more than 40% of the budget on Meta.")
        self.assertEqual(s["findings"], [])
        self.assertEqual(s["opinion"]["ceiling"], 100000)
        self.assertEqual(s["opinion"]["channel_limits"].get("platform:meta"), 40000)
        allocs = s["result"]["allocations_json"]
        meta_spend = sum(a["allocation_usd"] for a in allocs if "_sc_m" in a["scope"]["scope_id"])
        google_spend = sum(a["allocation_usd"] for a in allocs if "_sc_g" in a["scope"]["scope_id"])
        self.assertAlmostEqual(meta_spend, 400.0, places=2)
        self.assertAlmostEqual(google_spend, 600.0, places=2)

        s2 = self._run_case("Cap each channel at 35% of the wallet.")
        self.assertEqual(s2["findings"], [])
        self.assertEqual(s2["opinion"]["ceiling"], 100000)
        allocs2 = s2["result"]["allocations_json"]
        meta_spend2 = sum(a["allocation_usd"] for a in allocs2 if "_sc_m" in a["scope"]["scope_id"])
        google_spend2 = sum(a["allocation_usd"] for a in allocs2 if "_sc_g" in a["scope"]["scope_id"])
        self.assertAlmostEqual(meta_spend2, 350.0, places=2)
        self.assertAlmostEqual(google_spend2, 350.0, places=2)
        self.assertAlmostEqual(s2["result"]["unallocated_budget_usd"], 300.0, places=2)

    def test_zh_combined_global_and_channel_proportion_cap(self):
        s = self._run_case("本次最多动用80%余额，且Meta渠道不超过余额的三成。")
        self.assertEqual(s["findings"], [])
        self.assertEqual(s["opinion"]["ceiling"], 80000)
        self.assertEqual(s["opinion"]["channel_limits"].get("platform:meta"), 30000)
        allocs = s["result"]["allocations_json"]
        meta_spend = sum(a["allocation_usd"] for a in allocs if "_sc_m" in a["scope"]["scope_id"])
        google_spend = sum(a["allocation_usd"] for a in allocs if "_sc_g" in a["scope"]["scope_id"])
        self.assertAlmostEqual(meta_spend, 300.0, places=2)
        self.assertAlmostEqual(google_spend, 500.0, places=2)
        self.assertAlmostEqual(s["result"]["unallocated_budget_usd"], 200.0, places=2)

    def test_unmatched_channel_cap_does_not_conflate_with_global(self):
        s = self._run_case("Allocate the balance. Cap TikTok at $200.")
        self.assertEqual(s["findings"], [])
        self.assertEqual(s["opinion"]["ceiling"], 100000)
        self.assertIn("unmatched:tiktok", s["opinion"]["channel_limits"])
        total_alloc = sum(a["allocation_usd"] for a in s["result"]["allocations_json"])
        self.assertAlmostEqual(total_alloc, 1000.0, places=2)

    def test_adversarial_plus_one_cent_over_channel_cap_rejected_everywhere(self):
        s = self._run_case("Spend at most $800 total, and cap Meta at $300.")
        c = s["financial"]
        op = s["opinion"]
        options = s["options"]

        # Construct adversarial draft: Meta m1=$200.00 + Meta m2=$100.01 = $300.01 (+1 cent over $300 cap!)
        bad_draft = dict(s["draft"])
        bad_draft["funds"] = {
            "v5_chan_dlv_m1": 20000,
            "v5_chan_dlv_m2": 10001,
            "v5_chan_dlv_g1": 49999,
        }
        bad_draft["remaining"] = c["wallet"] - sum(bad_draft["funds"].values())

        # 1) Independent comparison layer MUST reject
        ic_err = funding.independent_compare(c, op, bad_draft, options=options)
        self.assertIn("channel budget cap violated", ic_err)

        # 2) Audit policy_findings & compare MUST reject
        pf_err = audit.policy_findings(op, bad_draft, c)
        self.assertIn("channel budget cap violated", pf_err)
        cmp_err = audit.compare(c, op, bad_draft)
        self.assertIn("channel budget cap violated", cmp_err)

        # 3) Audit release layer MUST fail closed (manual_review, recommendation=None)
        rec = {
            "decision": "recommend",
            "clarification": None,
            "recommendation": bad_draft,
            "history": [{"draft": bad_draft, "findings": []}],
            "blind": {"value": op},
        }
        rel = audit.release(rec)
        self.assertEqual(rel["decision"], "manual_review")
        self.assertIsNone(rel["recommendation"])
        self.assertIn("channel budget cap violated", rel["findings"])

    def test_llm_intent_channel_cap_not_conflated_with_global_ceiling(self):
        s = self._run_case("Allocate budget across placements.")
        c = s["financial"]
        case = s["case"]
        case["request"]["question"] = "Allocate budget; keep Meta at 30% of wallet."
        c["request"] = funding.directions(case["request"]["question"], c["wallet"])
        # Simulate LLM returning a channel cap quote directly
        base_rule = audit.authorization(dict(c, request=""))
        intent = {
            "source": "local_llm_agent",
            "budget_kind": "cap",
            "budget_value_type": "ratio",
            "ratio_numerator": 30,
            "ratio_denominator": 100,
            "usd_amount": "",
            "budget_base": "wallet",
            "is_approximate": False,
            "verbatim_budget_quote": "keep Meta at 30% of wallet",
        }
        new_rule, note = funding._integrate_llm_budget_intent(c, base_rule, case, intent)
        self.assertTrue(note["llm_budget_applied"])
        self.assertEqual(new_rule["ceiling"], 100000)
        self.assertEqual(new_rule["channel_limits"].get("platform:meta"), 30000)


class NoNewExperimentProhibitionTests(unittest.TestCase):
    def _run_with_ab(self, question: str):
        with tempfile.TemporaryDirectory() as root:
            q = _make_req("v5_exp", question)
            q["budget_usd"] = "1000"
            _build_multi_channel_sqlite(Path(root), [q], with_ab_test=True)
            db = source.Sample(data_dir=Path(root))
            try:
                app = decision_agent.build_graph(db, ToolsOnlyClient())
                return app.invoke({"request": q})
            finally:
                db.close()

    def test_en_prohibition_emits_zero_proposed_and_keeps_historical(self):
        s = self._run_with_ab(
            "Allocate the $1,000 budget using the completed A/B test results. Do not propose or launch any new experiments."
        )
        self.assertEqual(s["findings"], [])
        self.assertTrue(s["opinion"]["no_new_experiments"])
        comps = s["result"]["comparisons_json"]
        proposed = [x for x in comps if x.get("status") == "proposed"]
        completed = [x for x in comps if x.get("status") != "proposed"]
        self.assertEqual(len(proposed), 0)
        self.assertGreaterEqual(len(completed), 1)
        self.assertTrue(s["result"]["allocations_json"])
        self.assertIn("No new experiment proposed", s["result"]["rationale"])

    def test_zh_prohibition_emits_zero_proposed_and_keeps_historical(self):
        s = self._run_with_ab("按历史已完成实验结果分配预算，禁止发起或提出新的 A/B 测试。")
        self.assertEqual(s["findings"], [])
        self.assertTrue(s["opinion"]["no_new_experiments"])
        comps = s["result"]["comparisons_json"]
        self.assertEqual([x for x in comps if x.get("status") == "proposed"], [])
        self.assertGreaterEqual(len(comps), 1)
        self.assertTrue(s["result"]["allocations_json"])

    def test_spend_phrased_prohibition_does_not_pause_rollout(self):
        s = self._run_with_ab("Allocate the $1,000 wallet across eligible channels. Do not spend any budget on new experiments.")
        self.assertEqual(s["findings"], [])
        self.assertEqual(s["opinion"]["ceiling"], 100000)
        self.assertTrue(s["opinion"]["no_new_experiments"])
        self.assertEqual([x for x in s["result"]["comparisons_json"] if x.get("status") == "proposed"], [])
        self.assertTrue(s["result"]["allocations_json"])

    def test_adversarial_injected_proposed_experiment_blocked_by_audit(self):
        s = self._run_with_ab("Allocate budget. No new experiments or split tests allowed.")
        c = s["financial"]
        op = s["opinion"]
        bad_draft = dict(s["draft"], proposal={"arms": ["A", "B"], "metric": "events"})

        ic_err = funding.independent_compare(c, op, bad_draft, options=s["options"])
        self.assertIn("new proposed experiments prohibited by client instructions", ic_err)

        pf_err = audit.policy_findings(op, bad_draft, c)
        self.assertIn("new proposed experiments prohibited by client instructions", pf_err)

        rec = {
            "decision": "recommend",
            "clarification": None,
            "recommendation": bad_draft,
            "history": [{"draft": bad_draft, "findings": []}],
            "blind": {"value": op},
        }
        rel = audit.release(rec)
        self.assertEqual(rel["decision"], "manual_review")
        self.assertIsNone(rel["recommendation"])

    def test_negative_controls_historical_reference_and_open_brief(self):
        # Historical reference + positive follow-up ask -> allowed to propose experiment
        s = self._run_with_ab(
            "Review the completed A/B test results, allocate the budget, and propose a follow-up message test."
        )
        self.assertEqual(s["findings"], [])
        self.assertFalse(s["opinion"]["no_new_experiments"])
        proposed = [x for x in s["result"]["comparisons_json"] if x.get("status") == "proposed"]
        self.assertEqual(len(proposed), 1)

        # Ordinary open brief with KPIs -> no false block
        s_open = self._run_with_ab(
            "Keep CPA under $25 and CTR above 2%. Allocate the $1,000 budget to maximize conversions."
        )
        self.assertEqual(s_open["findings"], [])
        self.assertEqual(s_open["opinion"]["ceiling"], 100000)
        self.assertFalse(s_open["opinion"]["no_new_experiments"])
        self.assertAlmostEqual(
            sum(a["allocation_usd"] for a in s_open["result"]["allocations_json"]),
            1000.0,
            places=2,
        )


if __name__ == "__main__":
    unittest.main()
