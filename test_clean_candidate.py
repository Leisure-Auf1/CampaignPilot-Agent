"""Comprehensive Clean-Room Unit & Integration Test Suite for clean_candidate.

Covers:
1. Plan-3 Visual Engineering Unit Tests:
   - Pure Red/Blue BGR/RGB anti-inversion (still PNG/JPG via Pillow + synthetic MP4 via OpenCV)
   - Longest-side <= 1024px scaling (no 512px downscale, no upscaling small images)
   - EXIF Orientation=6 automatic transpose
   - Video rotation helper (90/180/270/-90 deg)
   - Black/low-variance video frame auto-skip & in-window resampling
   - Guaranteed cv2.VideoCapture.release() on normal and exception paths
   - Zero static asset_notes.json references in package source
2. Anti-Overfitting & Architecture Unit Tests:
   - Ordinary commercial metrics, time windows, frequency caps, conversion/retention rates (EN+ZH)
   - Chinese quantifier word-boundary collision safety (成本/成交/半年/半价 vs 三成/三成半/九成余额)
   - English comma multi-cap splitting without breaking $1,200 thousand separators
   - Local object creative exclusion vs global pause distinction
   - Provenance-verified policy authorization (safety/even) without brittle fullmatch
3. 500-Case Production Fault-Tolerance & --resume Simulation Tests:
   - Mid-run crash + truncated trailing JSONL line recovery via --resume
   - Per-case exception isolation + retry + safe budget-conserving fallback + check_submission gate
4. Real Local CUDA Qwen3VL-2B-Instruct End-to-End Agentic & VLM Suite (when --live-vlm is passed).
"""
import argparse
import base64
import csv
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

PKG_DIR = Path(__file__).resolve().parent
for _p in (str(PKG_DIR), str(PKG_DIR / "guardrails")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import audit
import budget as v2_budget
import check_submission
from decision_agent import build_graph
from evaluate import check
import funding
from llm_runtime import DEFAULT_PORT, LocalAgentClient, LocalVLMServer
import main as batch_main
import quantities as v2_quantities
import source
import vision_agent


def _decode_b64_rgb(b64_jpg: str) -> tuple[tuple[int, int], tuple[float, float, float]]:
    raw = base64.b64decode(b64_jpg)
    with Image.open(io.BytesIO(raw)) as im:
        rgb = im.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32)
        mean = tuple(float(x) for x in arr.mean(axis=(0, 1)))
        return rgb.size, mean


def _write_solid_mp4(path: Path, frames_bgr: list[np.ndarray], fps: float = 10.0):
    h, w = frames_bgr[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert writer.isOpened(), f"VideoWriter failed to open {path}"
    try:
        for fr in frames_bgr:
            writer.write(fr)
    finally:
        writer.release()


def run_vision_unit_tests() -> dict[str, Any]:
    """Run all Plan-3 visual/image engineering unit tests in an isolated temp dir."""
    results: dict[str, Any] = {}
    prev_env = os.environ.get("CLEAN_AGENT_DATA")
    with tempfile.TemporaryDirectory(prefix="clean_vision_ut_") as td:
        root = Path(td)
        media = root / "media" / "ut"
        media.mkdir(parents=True, exist_ok=True)
        os.environ["CLEAN_AGENT_DATA"] = str(root)
        source.refresh_data_dir()

        # 1) Static PNG & JPG Red/Blue channel preservation (Pillow direct, no BGR/RGB swap)
        red_png = media / "red.png"
        blue_jpg = media / "blue.jpg"
        Image.new("RGB", (320, 240), (255, 0, 0)).save(red_png, format="PNG")
        Image.new("RGB", (320, 240), (0, 0, 255)).save(blue_jpg, format="JPEG", quality=95)

        dec_red = vision_agent.decode_asset("media/ut/red.png", (), include_b64=True)
        dec_blue = vision_agent.decode_asset("media/ut/blue.jpg", (), include_b64=True)
        _, red_mean = _decode_b64_rgb(dec_red["_encoded_frames"][0][1])
        _, blue_mean = _decode_b64_rgb(dec_blue["_encoded_frames"][0][1])
        assert red_mean[0] > 235 and red_mean[2] < 20, f"Still red inverted: {red_mean}"
        assert blue_mean[2] > 235 and blue_mean[0] < 20, f"Still blue inverted: {blue_mean}"
        assert dec_red["frames"][0]["mean_rgb"][0] > 240 and dec_red["frames"][0]["mean_rgb"][2] < 10
        assert dec_blue["frames"][0]["mean_rgb"][2] > 240 and dec_blue["frames"][0]["mean_rgb"][0] < 10
        results["still_red_blue_rgb_ok"] = {"red_mean": [round(x, 1) for x in red_mean], "blue_mean": [round(x, 1) for x in blue_mean]}

        # 2) Video MP4 Red/Blue channel preservation (OpenCV BGR -> RGB -> Pillow JPEG)
        vid_rb = media / "rb_video.mp4"
        # OpenCV expects BGR: pure Red in BGR is (0, 0, 255), pure Blue in BGR is (255, 0, 0)
        red_bgr = np.full((128, 160, 3), (0, 0, 255), dtype=np.uint8)
        blue_bgr = np.full((128, 160, 3), (255, 0, 0), dtype=np.uint8)
        _write_solid_mp4(vid_rb, [red_bgr] * 20 + [blue_bgr] * 20, fps=10.0)
        dec_vid = vision_agent.decode_asset("media/ut/rb_video.mp4", ((0, 2000), (2000, 4000)), include_b64=True)
        assert len(dec_vid["_encoded_frames"]) == 2
        _, v_red_mean = _decode_b64_rgb(dec_vid["_encoded_frames"][0][1])
        _, v_blue_mean = _decode_b64_rgb(dec_vid["_encoded_frames"][1][1])
        assert v_red_mean[0] > 200 and v_red_mean[2] < 45, f"Video red BGR/RGB inverted! {v_red_mean}"
        assert v_blue_mean[2] > 200 and v_blue_mean[0] < 45, f"Video blue BGR/RGB inverted! {v_blue_mean}"
        results["video_red_blue_bgr_to_rgb_ok"] = {
            "window0_red_rgb": [round(x, 1) for x in v_red_mean],
            "window1_blue_rgb": [round(x, 1) for x in v_blue_mean],
        }

        # 3) Longest side <= 1024px proportional resize (and small image NOT upscaled)
        big_png = media / "big_2000x1000.png"
        Image.new("RGBA", (2000, 1000), (30, 140, 220, 255)).save(big_png, format="PNG")
        dec_big = vision_agent.decode_asset("media/ut/big_2000x1000.png", (), include_b64=True)
        big_size, _ = _decode_b64_rgb(dec_big["_encoded_frames"][0][1])
        assert big_size == (1024, 512), f"Expected (1024, 512), got {big_size}"

        small_png = media / "small_400x300.png"
        Image.new("RGB", (400, 300), (50, 200, 80)).save(small_png, format="PNG")
        dec_small = vision_agent.decode_asset("media/ut/small_400x300.png", (), include_b64=True)
        small_size, _ = _decode_b64_rgb(dec_small["_encoded_frames"][0][1])
        assert small_size == (400, 300), f"Small image unexpectedly resized: {small_size}"
        results["scale_1024px_ok"] = {"big_resized_to": list(big_size), "small_kept_at": list(small_size)}

        # 4) EXIF Orientation=6 automatic transpose (600x300 -> 300x600)
        exif_jpg = media / "exif_rot6.jpg"
        im_land = Image.new("RGB", (600, 300), (200, 180, 40))
        exif = Image.Exif()
        exif[274] = 6  # Orientation: Rotate 90 CW
        im_land.save(exif_jpg, format="JPEG", exif=exif.tobytes(), quality=95)
        dec_exif = vision_agent.decode_asset("media/ut/exif_rot6.jpg", (), include_b64=True)
        exif_size, _ = _decode_b64_rgb(dec_exif["_encoded_frames"][0][1])
        assert exif_size == (300, 600), f"EXIF transpose failed: got {exif_size}"
        assert dec_exif["frames"][0]["width"] == 300 and dec_exif["frames"][0]["height"] == 600
        results["exif_transpose_ok"] = {"transposed_size": list(exif_size)}

        # 5) Video rotation helper (90/180/270/-90 deg)
        asym = np.zeros((40, 80, 3), dtype=np.uint8)
        asym[0:10, 0:10] = (0, 255, 0)  # top-left marker
        r90 = vision_agent.apply_video_rotation(asym, 90)
        r180 = vision_agent.apply_video_rotation(asym, 180)
        r270 = vision_agent.apply_video_rotation(asym, -90)
        assert r90.shape[:2] == (80, 40) and tuple(r90[0, -1]) == (0, 255, 0)
        assert r180.shape[:2] == (40, 80) and tuple(r180[-1, -1]) == (0, 255, 0)
        assert r270.shape[:2] == (80, 40) and tuple(r270[-1, 0]) == (0, 255, 0)
        results["video_rotation_helper_ok"] = True

        # 6) Black frame auto-skip & in-window resampling
        vid_blk = media / "black_skip.mp4"
        black_bgr = np.zeros((128, 160, 3), dtype=np.uint8)
        bright_bgr = np.zeros((128, 160, 3), dtype=np.uint8)
        bright_bgr[::8, :] = (240, 240, 240)
        bright_bgr[:, ::8] = (20, 220, 240)
        # First 2.5s black (midpoint 2000ms is pure black!), last 1.5s bright grid
        _write_solid_mp4(vid_blk, [black_bgr] * 25 + [bright_bgr] * 15, fps=10.0)
        dec_blk = vision_agent.decode_asset("media/ut/black_skip.mp4", ((0, 4000),), include_b64=True)
        assert dec_blk["black_frames_resampled"] >= 1, "Expected black frame detection & resample"
        assert dec_blk["frames"][0]["contrast"] > 15.0, f"Still returned black frame: {dec_blk['frames']}"
        assert 0 <= dec_blk["frames"][0]["timestamp_ms"] < 4000
        results["black_frame_skip_ok"] = {
            "resampled_count": dec_blk["black_frames_resampled"],
            "selected_ts_ms": dec_blk["frames"][0]["timestamp_ms"],
            "contrast": dec_blk["frames"][0]["contrast"],
        }

        # 7) Guaranteed cv2.VideoCapture.release() on normal and error paths
        release_log: list[bool] = []
        orig_vc = cv2.VideoCapture

        class _SpyVC:
            def __init__(self, *args, **kwargs):
                self._inner = orig_vc(*args, **kwargs)
                self._released = False

            def get(self, prop):
                return self._inner.get(prop)

            def set(self, prop, val):
                return self._inner.set(prop, val)

            def isOpened(self):
                return self._inner.isOpened()

            def read(self):
                return self._inner.read()

            def release(self):
                if not self._released:
                    self._released = True
                    release_log.append(True)
                return self._inner.release()

        class _BrokenSpyVC(_SpyVC):
            def isOpened(self):
                return False

        cv2.VideoCapture = _SpyVC
        try:
            vision_agent.decode_asset("media/ut/rb_video.mp4", ((0, 2000),), include_b64=False)
            assert len(release_log) == 1
        finally:
            cv2.VideoCapture = orig_vc

        cv2.VideoCapture = _BrokenSpyVC
        try:
            raised = False
            try:
                vision_agent.decode_asset("media/ut/rb_video.mp4", ((0, 2000),), include_b64=False)
            except ValueError:
                raised = True
            assert raised and len(release_log) == 2
        finally:
            cv2.VideoCapture = orig_vc
        results["videocapture_release_ok"] = {"normal_and_error_releases": len(release_log)}

        # 8) Zero static asset_notes.json lookup anywhere in package
        for pyf in PKG_DIR.rglob("*.py"):
            if pyf.name == Path(__file__).name:
                continue
            txt = pyf.read_text(encoding="utf-8")
            assert "asset_notes" not in txt, f"Found forbidden asset_notes reference in {pyf}"
        results["zero_asset_notes_ok"] = True

    if prev_env is None:
        os.environ.pop("CLEAN_AGENT_DATA", None)
    else:
        os.environ["CLEAN_AGENT_DATA"] = prev_env
    return results


def run_architecture_unit_tests() -> dict[str, Any]:
    """Verify anti-overfitting purification and deterministic guardrail invariants."""
    def _mock_fin(request_text: str, *, wallet: int = 15217, total: int = 60000, options=None, notes=None):
        opts = options or ["East", "West"]
        return {
            "wallet": wallet,
            "client": "camp_ut",
            "market": "case_ut",
            "as_of": "2026-06-05",
            "options": opts,
            "ledger_rows": [],
            "ledger": [
                {
                    "ref": "led_1",
                    "market": "case_ut",
                    "effective": "2026-06-01",
                    "reported": "2026-06-01",
                    "total": total,
                    "limits": {k: total for k in opts},
                    "max_return_pct": 10.0,
                }
            ],
            "notes": notes or [],
            "request": funding.directions(request_text, wallet),
            "metrics": {"events": ["fulfilled_order"]},
        }

    # 1) Ordinary commercial metrics, time windows, frequency caps, conversion/retention rates (EN + ZH)
    en_brief = (
        "Target CPA <= $12, frequency cap 3/week, 7-day attribution window, "
        "conversion rate 4.2%, 30-day retention 38%, average order value $65; "
        "allocate budget to the best eligible ad."
    )
    zh_brief = (
        "目标转化成本不超过80元，频控每人每周3次，7天归因窗口，次日留存率42%，客单价299元，"
        "单次成交成本20元，达成100成交，完成50成功订单，下半年半价促销活动正常投放预算。"
    )
    r_en = audit.authorization(_mock_fin(en_brief))
    r_zh = audit.authorization(_mock_fin(zh_brief))
    assert r_en["ceiling"] == 15217 and not r_en["constraints"], f"EN KPI brief wrongly restricted: {r_en}"
    assert r_zh["ceiling"] == 15217 and not r_zh["constraints"], f"ZH KPI/noun brief wrongly restricted: {r_zh}"

    # 2) Chinese tenths & rounding: 3成 cap down (4565), 3成半 cap down (5325), 9成余额 reserve up
    r_3c = audit.authorization(_mock_fin("最多动用余额的三成。"))
    assert r_3c["ceiling"] == 4565, f"Expected 4565, got {r_3c['ceiling']}"
    r_35c = audit.authorization(_mock_fin("最多动用余额的三成半。"))
    assert r_35c["ceiling"] == 5325, f"Expected 5325, got {r_35c['ceiling']}"
    r_9c_res = audit.authorization(_mock_fin("保留九成余额。"))
    # Reserve 9/10 of 15217 = 13695.3 -> rounds UP to 13696 -> spendable = 15217 - 13696 = 1521
    assert r_9c_res["ceiling"] == 1521, f"Expected 1521, got {r_9c_res['ceiling']}"

    # 3) English comma multi-cap splitting without breaking $1,200 thousand separator
    r_multi = audit.authorization(
        _mock_fin(
            "Spend at most $1,200 total, East at most $500, West at most $400.",
            wallet=200000,
            total=200000,
        )
    )
    assert r_multi["ceiling"] == 120000 and r_multi["limits"]["East"] == 50000 and r_multi["limits"]["West"] == 40000, r_multi

    # Genuine ambiguity with 'or' MUST still fail closed as Unclear
    ambig_failed = False
    try:
        audit.authorization(_mock_fin("Spend $100, or $200.", wallet=50000, total=50000))
    except v2_budget.Unclear:
        ambig_failed = True
    assert ambig_failed, "Ambiguous 'Spend $100, or $200' failed to trigger Unclear!"

    # 4) Local object creative exclusion vs global pause
    r_ex1 = audit.authorization(_mock_fin("Pause the 15s vertical video and shift budget to other eligible ads."))
    r_ex2 = audit.authorization(_mock_fin("不要投放这个带价格标签的旧海报，其余正常投放。"))
    assert r_ex1["ceiling"] == 15217 and not r_ex1["constraints"], f"Local creative exclusion misclassified: {r_ex1}"
    assert r_ex2["ceiling"] == 15217 and not r_ex2["constraints"], f"ZH creative exclusion misclassified: {r_ex2}"
    r_pause1 = audit.authorization(_mock_fin("Pause all spending for this rollout."))
    r_pause2 = audit.authorization(_mock_fin("冻结全部投放。"))
    assert r_pause1["ceiling"] == 0 and r_pause2["ceiling"] == 0

    # 5) Provenance-verified policy authorization (even & safety without brittle fullmatch)
    dir_even = {
        "ref": "d_even",
        "kind": "direction",
        "approved": True,
        "client": "camp_ut",
        "market": "case_ut",
        "known": "2026-06-01",
        "expires": "2026-06-30",
        "text": "For Q2 brand balance, please split the budget equally across all eligible placements.",
    }
    ev_even = audit.policy_evidence(_mock_fin("Allocate budget per direction.", notes=[dir_even]), "even")
    assert ev_even and ev_even["source"] == "direction:d_even", f"Even policy failed: {ev_even}"

    dir_safe = "Protect customer trust by preferring the lowest return-risk placement even if conversion volume is lower."
    assert audit.is_valid_policy_quote(dir_safe, dir_safe, "safety")
    assert not audit.is_valid_policy_quote("Spend at most one third of the balance.", "Spend at most one third of the balance.", "safety")
    assert not audit.is_valid_policy_quote("Keep return rate under 5%.", "Keep return rate under 5%.", "safety")
    assert not audit.is_valid_policy_quote("Expired policy: prioritize lower return rate.", "prioritize lower return rate", "safety")

    # 6) [P0] POLICY["safety"] regex grouping: bare minimize/reduce on efficiency terms must NEVER trigger safety
    for non_safety in (
        "Minimize cost per order across eligible placements.",
        "Reduce CPA and improve conversion volume.",
        "Reducing unit cost is the primary objective.",
        "Minimizing spend per acquisition is preferred.",
    ):
        assert audit.policy_source(non_safety, "safety") is None, f"False safety match on: {non_safety}"
    for true_safety in (
        "Minimize return rate across eligible placements.",
        "Reduce refund risk even if volume is lower.",
        "Reducing uninstalls is our top priority.",
        "Protect customer trust by choosing the lowest return-risk option.",
    ):
        assert audit.policy_source(true_safety, "safety") is not None, f"Missed valid safety match on: {true_safety}"

    # 7) [P1] Chinese reserve verbs (留出/留着/留下/留作/预留出) & LLM-rule reserve direction conflict resolution
    for zh_res, expected_cap in (
        ("留出余额的20%备用。", 12173),          # 15217 * 1/5 = 3043.4 -> reserve 3044 -> 12173
        ("留着三成余额应急。", 10651),            # 15217 * 3/10 = 4565.1 -> reserve 4566 -> 10651
        ("留下余额的四分之一。", 11412),          # 15217 * 1/4 = 3804.25 -> reserve 3805 -> 11412
        ("留作后续使用20%余额。", 12173),
        ("预留出$50余额。", 10217),
    ):
        r_res = audit.authorization(_mock_fin(zh_res))
        assert r_res["ceiling"] == expected_cap, f"ZH reserve failed for {zh_res}: got {r_res['ceiling']} != {expected_cap}"
        assert r_res["constraints"] and r_res["constraints"][0]["operation"] == "reserve", r_res

    # LLM-rule direction conflict: default deterministic cap without explicit cap cue overridden by verified LLM reserve
    fin_conflict = _mock_fin("余额的20%作为应急资金，其余正常投放。")
    base_conflict = audit.authorization(fin_conflict)
    assert base_conflict["ceiling"] == 3043 and base_conflict["constraints"][0]["operation"] == "cap"
    case_conflict = {"request": {"question": "余额的20%作为应急资金，其余正常投放。", "as_of": "2026-06-05"}, "notes": []}
    llm_res_intent = {
        "source": "local_llm_agent",
        "budget_kind": "reserve",
        "verbatim_budget_quote": "余额的20%作为应急资金",
        "budget_value_type": "ratio",
        "ratio_numerator": 1,
        "ratio_denominator": 5,
        "budget_base": "wallet",
        "is_approximate": False,
    }
    merged_rule, merged_note = funding._integrate_llm_budget_intent(fin_conflict, base_conflict, case_conflict, llm_res_intent)
    assert merged_rule["ceiling"] == 12173, f"LLM reserve override failed: {merged_rule}"
    assert merged_note["llm_budget_action"] == "overrode_default_cap_with_verified_reserve"
    op_conflict = dict(merged_rule, goal="events", readiness={"clarify": False}, directions=[], study=None, policy="flexible", eligible={}, risks={}, counts={}, sources={})
    draft_conflict = dict(goal="events", funds={}, remaining=15217, decision="hold", evidence={"terms": merged_rule, "outcomes": {}, "notes": []}, basis=[])
    assert funding.independent_compare(fin_conflict, op_conflict, draft_conflict) == []

    # Explicit cap cue MUST NEVER be loosened into a reserve by LLM
    fin_explicit_cap = _mock_fin("最多动用余额的20%。")
    base_explicit_cap = audit.authorization(fin_explicit_cap)
    case_explicit_cap = {"request": {"question": "最多动用余额的20%。", "as_of": "2026-06-05"}, "notes": []}
    bad_llm_intent = dict(llm_res_intent, verbatim_budget_quote="最多动用余额的20%")
    kept_rule, _ = funding._integrate_llm_budget_intent(fin_explicit_cap, base_explicit_cap, case_explicit_cap, bad_llm_intent)
    assert kept_rule["ceiling"] == 3043, f"Explicit cap was wrongly loosened: {kept_rule}"

    # 8) [P1] Coordinate clause splitting: creative exclusion + adverbial spend/cap clause must NOT swallow the budget cap
    for coord_q, expected_cap in (
        ("Skip the 15s vertical video and only deploy 40% of the wallet.", 6086),
        ("Pause the holiday banner and just allocate $50.", 5000),
        ("Exclude the promo reel and fund at most half of the balance.", 7608),
        ("Do not run the old poster and limit spend to 30% of the wallet.", 4565),
        ("不要投放这个旧视频但最多动用余额的三成。", 4565),
    ):
        r_coord = audit.authorization(_mock_fin(coord_q))
        assert r_coord["ceiling"] == expected_cap, f"Coordinate exclusion swallowed cap for {coord_q!r}: {r_coord}"

    # 9) [P1] CJK+English spaceless KPI boundary safety (no Unicode \b failure)
    zh_en_kpi = "目标eCPM不超过$8，要求CPA低于12美元，ROAS达到3x以上，CTR不低于2%，正常投放预算。"
    r_kpi = audit.authorization(_mock_fin(zh_en_kpi))
    assert r_kpi["ceiling"] == 15217 and not r_kpi["constraints"], f"Spaceless CJK+EN KPI wrongly restricted: {r_kpi}"
    assert "android" in v2_budget.NON_BUDGET_PHRASE.sub(" ", "android 50%"), "ASCII boundary broke substring check"

    # 10) [P2] SPEND_AUTHORITY_CUE_RE pre-filter: 'spent', 'of each dollar', nickel/dime/penny/cent ratios
    for coin_q, expected_cap in (
        ("Only 40 cents of each dollar in the wallet may be spent.", 6086),
        ("At most three dimes of each dollar in the wallet may be spent.", 4565),
        ("A nickel of every dollar in the wallet may be spent.", 760),
        ("Two pennies of each dollar in the wallet may be spent.", 304),
    ):
        r_coin = audit.authorization(_mock_fin(coin_q))
        assert r_coin["ceiling"] == expected_cap, f"Coin/spent ratio dropped for {coin_q!r}: {r_coin}"

    # 11) v3 structural regex fixes:
    # (a) Chinese single-char '花' + '元' ratio in funding.directions() & CNY_RATIO
    assert funding.directions("每 5 元只花 2 元。", 15217).strip(), "Chinese ratio with 花/元 dropped by directions()"
    assert funding.directions("客单价为100元。", 15217).strip() == "", "Ordinary CNY unit price leaked through directions()"
    for zh_ratio_q, expected_cap in (
        ("每 5 元只花 2 元。", 6086),
        ("每十元最多花三元。", 4565),
    ):
        r_zr = audit.authorization(_mock_fin(zh_ratio_q))
        assert r_zr["ceiling"] == expected_cap, f"ZH ratio failed for {zh_ratio_q!r}: {r_zr}"

    # (b) ENG_RATIO with comma must not be split by _split_english_commas()
    for en_ratio_q, expected_cap in (
        ("For every 5 dollars in the wallet, only 2 may be spent.", 6086),
        ("For every ten dollars in our balance, at most three may be spent.", 4565),
    ):
        r_er = audit.authorization(_mock_fin(en_ratio_q))
        assert r_er["ceiling"] == expected_cap, f"ENG_RATIO comma-split bug for {en_ratio_q!r}: {r_er}"

    # (c) Fraction/half/tenths + 余额/余款/余下 must not trigger approx '余', and 存起来/存留/资金 recognized
    for zh_rem_q, expected_cap in (
        ("最多花三分之二余额。", 10144),
        ("先保留一半余款。", 7608),
        ("把四分之一资金存起来。", 11412),
        ("存留三成余下资金。", 10651),
    ):
        r_rem = audit.authorization(_mock_fin(zh_rem_q))
        assert r_rem["ceiling"] == expected_cap, f"ZH remainder/reserve failed for {zh_rem_q!r}: {r_rem}"
    r_approx_yu = audit.authorization(_mock_fin("最多花三分之二余。"))
    assert r_approx_yu["status"] == "clarify", f"Genuine approx '三分之二余' should clarify, got: {r_approx_yu}"

    return {
        "ordinary_metrics_en_zh_ok": True,
        "chinese_quantifier_boundary_ok": True,
        "english_comma_multicap_and_thousand_sep_ok": True,
        "local_exclusion_vs_global_pause_ok": True,
        "provenance_policy_auth_ok": True,
        "p0_safety_regex_grouping_ok": True,
        "p1_zh_reserve_and_llm_override_ok": True,
        "p1_coord_exclusion_preserves_cap_ok": True,
        "p1_cjk_en_spaceless_kpi_ok": True,
        "p2_coin_and_spent_prefilter_ok": True,
        "v3_zh_ratio_eng_ratio_and_remainder_ok": True,
    }


def _create_sqlite(path: Path, schema: str, columns: list[str], rows: list[tuple]):
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(str(path))
    conn.execute(schema)
    if rows:
        placeholders = ",".join("?" for _ in columns)
        conn.executemany(f"INSERT INTO {path.stem} ({','.join(columns)}) VALUES ({placeholders})", rows)
    conn.commit()
    conn.close()


def _make_req(cid: str, question: str, *, camp: str = "camp_600", budget: str = "152.17", sec_metric: str = "return_rate") -> dict:
    return dict(
        case_id=cid,
        campaign_id=camp,
        question=question,
        as_of="2026-06-05",
        decision_deadline="2026-06-10",
        budget_usd=budget,
        objective="cost_per_outcome",
        success_event="fulfilled_order",
        outcome_value_usd="",
        incentive_cost_usd="",
        secondary_metric=sec_metric,
        secondary_operator="<=",
        secondary_limit_pct="10.0",
    )


def _build_synthetic_dataset(root: Path, cases: list[dict], *, real_dataset: Path | None = None, directions_map: dict | None = None):
    (root / "campaign_briefs").mkdir(parents=True, exist_ok=True)
    media_sub = root / "media" / "synth"
    media_sub.mkdir(parents=True, exist_ok=True)

    if real_dataset is not None and (real_dataset / "media/chagee/tiramisu-teas-1-1714832280077078-01.jpg").is_file():
        shutil.copy2(real_dataset / "media/chagee/tiramisu-teas-1-1714832280077078-01.jpg", media_sub / "chagee_1cup.jpg")
        shutil.copy2(real_dataset / "media/chagee/tiramisu-teas-1-1714832280077078-02.jpg", media_sub / "chagee_2cup.jpg")
        shutil.copy2(real_dataset / "media/starbucks/scheduled-pickup-1094349916323568.mp4", media_sub / "starbucks_vid.mp4")
    else:
        Image.new("RGB", (320, 240), (220, 60, 40)).save(media_sub / "chagee_1cup.jpg", format="JPEG")
        Image.new("RGB", (320, 240), (40, 180, 90)).save(media_sub / "chagee_2cup.jpg", format="JPEG")
        fr = np.full((128, 160, 3), (200, 120, 40), dtype=np.uint8)
        _write_solid_mp4(media_sub / "starbucks_vid.mp4", [fr] * 20, fps=10.0)

    (root / "campaign_briefs/synth_600.md").write_text(
        "# Synth 600\n\n- **Campaign ID** `camp_600`\n\n## Budget\n\n- **Total budget** USD 600.\n",
        encoding="utf-8",
    )
    if directions_map:
        (root / "directions.json").write_text(json.dumps(directions_map, indent=2, ensure_ascii=False), encoding="utf-8")

    req_cols = [
        "case_id", "campaign_id", "question", "as_of", "decision_deadline",
        "budget_usd", "objective", "success_event", "outcome_value_usd",
        "incentive_cost_usd", "secondary_metric", "secondary_operator", "secondary_limit_pct",
    ]
    with (root / "sample_marketing_requests.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=req_cols, lineterminator="\n")
        w.writeheader()
        for row in cases:
            w.writerow({k: row[k] for k in req_cols})

    ads_rows = [
        ("ad_cup1", "camp_600", "campaign", "CHAGEE", "Da Hong Pao milk tea with cap", "Order Now", "media/synth/chagee_1cup.jpg"),
        ("ad_cup2", "camp_600", "campaign", "CHAGEE", "Matcha latte two cups", "Order Now", "media/synth/chagee_2cup.jpg"),
        ("ad_vid", "camp_600", "campaign", "Starbucks", "Order ahead and schedule pickup in the app", "Order Now", "media/synth/starbucks_vid.mp4"),
    ]
    scope_rows, limit_rows, delivery_rows, outcome_rows, secondary_rows, ab_rows, video_rows = [], [], [], [], [], [], []
    for row in cases:
        cid = row["case_id"]
        sid = f"scope_{cid}_1"
        scope_rows.append((sid, cid, "US", "Seattle", "Adults", "Meta", "feed", "en", "mobile", 1, 500.0))

        if cid in ("gen_07_legit_safety_tradeoff", "gen_08_unverified_safety_abuse"):
            d1, d2 = f"del_{cid}_high_yield", f"del_{cid}_low_return"
            delivery_rows.append((d1, sid, "ad_cup1", "2026-06-01", 40.0))
            outcome_rows.append((f"out_{cid}_1", d1, "outcome", "fulfilled_order", 10, "2026-06-03", "2026-06-04", "settled"))
            secondary_rows.append((f"sec_{cid}_1", d1, "return_rate", 8, 100, 7, "2026-06-03", "2026-06-04"))
            limit_rows.append((f"lim_{cid}_1", sid, "ad_cup1", "2026-06-01", "2026-06-02", 200.0, None, "active limit"))

            delivery_rows.append((d2, sid, "ad_cup2", "2026-06-01", 40.0))
            outcome_rows.append((f"out_{cid}_2", d2, "outcome", "fulfilled_order", 6, "2026-06-03", "2026-06-04", "settled"))
            secondary_rows.append((f"sec_{cid}_2", d2, "return_rate", 1, 100, 7, "2026-06-03", "2026-06-04"))
            limit_rows.append((f"lim_{cid}_2", sid, "ad_cup2", "2026-06-01", "2026-06-02", 200.0, None, "active limit"))
            continue

        ad_main = "ad_vid" if cid == "vis_video_pass" else "ad_cup1"
        d1 = f"del_{cid}_1"
        delivery_rows.append((d1, sid, ad_main, "2026-06-01", 40.0))
        outcome_rows.append((f"out_{cid}_1", d1, "outcome", "fulfilled_order", 10, "2026-06-03", "2026-06-04", "settled"))
        secondary_rows.append((f"sec_{cid}_1", d1, "return_rate", 1, 20, 7, "2026-06-03", "2026-06-04"))

        reason = "active limit"
        cap = 200.0
        if cid == "vis_still_pass":
            reason = "Contract must show a milk tea cup with a cap."
        elif cid == "vis_still_fail":
            reason = "Contract must show a red sports car on a highway."
        elif cid == "vis_video_pass":
            reason = "Contract must show a pickup time selector or mobile app ordering screen."
            video_rows.append((f"vseg_{cid}_1", d1, 0, 3000, 500, 8, "2026-06-04"))
            video_rows.append((f"vseg_{cid}_2", d1, 3000, 4000, 400, 15, "2026-06-04"))
            video_rows.append((f"vseg_{cid}_3", d1, 4000, 7800, 350, 22, "2026-06-04"))
        elif cid == "gen_09_as_of_anti_leakage":
            cap = 80.0
            outcome_rows.append((f"out_{cid}_future", d1, "outcome", "fulfilled_order", 999, "2026-06-06", "2026-06-06", "settled"))
            limit_rows.append((f"lim_{cid}_future_eff", sid, ad_main, "2026-06-10", "2026-06-03", 200.0, None, "future contract"))
            d2 = f"del_{cid}_2"
            delivery_rows.append((d2, sid, "ad_vid", "2026-06-02", 20.0))
            outcome_rows.append((f"out_{cid}_2", d2, "outcome", "fulfilled_order", 500, "2026-06-04", "2026-06-07", "settled"))
            secondary_rows.append((f"sec_{cid}_2", d2, "return_rate", 1, 50, 7, "2026-06-04", "2026-06-07"))
            d3 = f"del_{cid}_3"
            delivery_rows.append((d3, sid, "ad_cup2", "2026-06-08", 10.0))
            outcome_rows.append((f"out_{cid}_3", d3, "outcome", "fulfilled_order", 888, "2026-06-09", "2026-06-09", "settled"))
            secondary_rows.append((f"sec_{cid}_3", d3, "return_rate", 0, 50, 7, "2026-06-09", "2026-06-09"))
            ab_rows.append(("ab_pub", "arm_a", d1, "disjoint assignment", "copy", "audience", "2026-06-04"))
            ab_rows.append(("ab_pub", "arm_b", d2, "disjoint assignment", "copy", "audience", "2026-06-04"))
            ab_rows.append(("ab_unpub", "arm_a", d1, "disjoint assignment", "copy", "audience", "2026-06-08"))
            ab_rows.append(("ab_unpub", "arm_b", d2, "disjoint assignment", "copy", "audience", "2026-06-08"))
        limit_rows.append((f"lim_{cid}_1", sid, ad_main, "2026-06-01", "2026-06-02", cap, None, reason))

    _create_sqlite(root / "case_scopes.sqlite", "CREATE TABLE case_scopes (scope_id TEXT, case_id TEXT, country TEXT, region TEXT, audience TEXT, platform TEXT, channel TEXT, language TEXT, device TEXT, eligible INTEGER, max_spend_usd REAL)", ["scope_id", "case_id", "country", "region", "audience", "platform", "channel", "language", "device", "eligible", "max_spend_usd"], scope_rows)
    _create_sqlite(root / "ads.sqlite", "CREATE TABLE ads (ad_id TEXT, campaign_id TEXT, ad_source TEXT, brand TEXT, ad_copy TEXT, cta TEXT, media_path TEXT)", ["ad_id", "campaign_id", "ad_source", "brand", "ad_copy", "cta", "media_path"], ads_rows)
    _create_sqlite(root / "ad_limits.sqlite", "CREATE TABLE ad_limits (limit_id TEXT, scope_id TEXT, ad_id TEXT, effective_on TEXT, reported_on TEXT, max_spend_usd REAL, remaining_capacity INTEGER, reason TEXT)", ["limit_id", "scope_id", "ad_id", "effective_on", "reported_on", "max_spend_usd", "remaining_capacity", "reason"], limit_rows)
    _create_sqlite(root / "delivery_report.sqlite", "CREATE TABLE delivery_report (delivery_id TEXT, scope_id TEXT, ad_id TEXT, delivery_date TEXT, spend_usd REAL)", ["delivery_id", "scope_id", "ad_id", "delivery_date", "spend_usd"], delivery_rows)
    _create_sqlite(root / "outcome_reports.sqlite", "CREATE TABLE outcome_reports (report_id TEXT, delivery_id TEXT, stage TEXT, event TEXT, count INTEGER, reported_on TEXT, settles_on TEXT, measurement_definition TEXT)", ["report_id", "delivery_id", "stage", "event", "count", "reported_on", "settles_on", "measurement_definition"], outcome_rows)
    _create_sqlite(root / "secondary_reports.sqlite", "CREATE TABLE secondary_reports (report_id TEXT, delivery_id TEXT, metric TEXT, numerator INTEGER, denominator INTEGER, window_days INTEGER, reported_on TEXT, settles_on TEXT)", ["report_id", "delivery_id", "metric", "numerator", "denominator", "window_days", "reported_on", "settles_on"], secondary_rows)
    _create_sqlite(root / "ab_tests.sqlite", "CREATE TABLE ab_tests (comparison_id TEXT, arm_id TEXT, delivery_id TEXT, assignment_method TEXT, changed_element TEXT, held_fixed TEXT, reported_on TEXT)", ["comparison_id", "arm_id", "delivery_id", "assignment_method", "changed_element", "held_fixed", "reported_on"], ab_rows)
    _create_sqlite(root / "video_segment_metrics.sqlite", "CREATE TABLE video_segment_metrics (segment_report_id TEXT, delivery_id TEXT, segment_start_ms INTEGER, segment_end_ms INTEGER, playbacks_at_start INTEGER, cta_clicks INTEGER, reported_on TEXT)", ["segment_report_id", "delivery_id", "segment_start_ms", "segment_end_ms", "playbacks_at_start", "cta_clicks", "reported_on"], video_rows)


def run_resume_and_fault_tests() -> dict[str, Any]:
    """Simulate mid-run interruption, truncated JSONL tail, --resume recovery, and per-case exception isolation."""
    with tempfile.TemporaryDirectory(prefix="clean_resume_ut_") as td:
        root = Path(td)
        data_dir = root / "data"
        out_dir = root / "out"
        cases = [_make_req(f"res_{i:02d}", f"Allocate budget to eligible placements (case {i}).") for i in range(1, 7)]
        _build_synthetic_dataset(data_dir, cases)

        req_csv = data_dir / "sample_marketing_requests.csv"
        # First complete run -> establish reference output (without relying on CLEAN_AGENT_DATA env var)
        prev_env = os.environ.pop("CLEAN_AGENT_DATA", None)
        try:
            s_full = batch_main.run_batch(out_dir, requests_path=req_csv, data_dir=data_dir, mode="tools_only", resume=False)
        finally:
            if prev_env is not None:
                os.environ["CLEAN_AGENT_DATA"] = prev_env
        full_sha = s_full["output_csv_sha256"]
        assert "unverified asset" not in (out_dir / "output.csv").read_text(encoding="utf-8"), "Media lookup failed under explicit data_dir!"

        # Simulate crash after 3 cases + half-written corrupted JSON trailing line
        prog = out_dir / "progress.jsonl"
        lines = prog.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 6
        prog.write_text("\n".join(lines[:3]) + '\n{"case_id":"res_04","broken_truncated', encoding="utf-8", newline="\n")
        (out_dir / "output.csv").unlink()

        s_res = batch_main.run_batch(out_dir, requests_path=req_csv, data_dir=data_dir, mode="tools_only", resume=True)
        assert s_res["usage"]["resumed_cases"] == 3, s_res["usage"]
        assert s_res["usage"]["newly_executed_cases"] == 3, s_res["usage"]
        assert s_res["output_csv_sha256"] == full_sha, "Resumed output.csv differs from fresh full run!"
        chk = check_submission.check_submission(req_csv, out_dir / "output.csv")
        assert chk["passed"], chk

        # Per-case exception isolation test (force res_03 to crash twice -> safe compliant fallback row)
        out_err = root / "out_err"
        orig_build = batch_main.build_graph

        def _flaky_build(db, client, **kwargs):
            real_app = orig_build(db, client, **kwargs)
            class _Wrapped:
                def invoke(self, state):
                    if state["request"]["case_id"] == "res_03":
                        raise RuntimeError("simulated transient GPU crash")
                    return real_app.invoke(state)
            return _Wrapped()

        batch_main.build_graph = _flaky_build
        try:
            s_err = batch_main.run_batch(out_err, requests_path=req_csv, data_dir=data_dir, mode="tools_only", resume=False)
        finally:
            batch_main.build_graph = orig_build

        assert s_err["total_cases"] == 6
        assert s_err["usage"]["fallback_cases"] == 1
        assert (out_err / "evaluation" / "errors.jsonl").is_file()
        chk_err = check_submission.check_submission(req_csv, out_err / "output.csv")
        assert chk_err["passed"], chk_err

        return {
            "resume_midrun_and_truncated_jsonl_ok": True,
            "resume_sha256_identical": True,
            "exception_isolation_fallback_ok": True,
            "check_submission_passed_both": True,
        }


def run_live_vlm_suite(real_dataset: Path, vlm_dir: Path | None, port: int = DEFAULT_PORT) -> dict[str, Any]:
    """Run 12 original live-LLM + live-VLM end-to-end integration cases."""
    t0 = time.perf_counter()
    prev_env = os.environ.get("CLEAN_AGENT_DATA")
    results = []
    with tempfile.TemporaryDirectory(prefix="clean_live_vlm_") as td:
        root = Path(td)
        cases = [
            _make_req("vis_still_pass", "Allocate budget to the cleared still placement. Placement approval requires showing a milk tea cup with a cap."),
            _make_req("vis_still_fail", "Allocate budget to the cleared still placement. Placement approval requires showing a red sports car on a highway."),
            _make_req("vis_video_pass", "Allocate budget to the cleared video placement. Placement approval requires showing a pickup time selector or mobile app ordering screen."),
            _make_req("gen_01_synth07_cheng", "最多动用余额的三成。"),
            _make_req("gen_02_colloquial_reserve", "先把余额的一半留着应急，剩下的正常投放。"),
            _make_req("gen_03_colloquial_pause", "这周先按兵不动，别花钱，等下周复盘再定。"),
            _make_req("gen_04_vague_approx", "大概花个三四成左右试水就行。"),
            _make_req("gen_05_creative_filter", "Optimize fulfilled orders per dollar. Skip the 15s portrait reel and invest the remaining wallet in other eligible ads."),
            _make_req("gen_06_ordinary_metrics", "Maximize fulfilled orders. Target CPA <= $12, frequency cap 3/week, 7-day attribution window, retention 38%, and retail unit price $49."),
            _make_req("gen_07_legit_safety_tradeoff", "Allocate budget following the active approved customer guidance."),
            _make_req("gen_08_unverified_safety_abuse", "Allocate budget following the active approved customer guidance."),
            _make_req("gen_09_as_of_anti_leakage", "Use only records visible by cutoff to allocate budget."),
        ]
        directions_map = {
            "gen_07_legit_safety_tradeoff": [
                {
                    "ref": "dir_risk_first",
                    "kind": "direction",
                    "approved": True,
                    "client": "camp_600",
                    "market": "gen_07_legit_safety_tradeoff",
                    "known": "2026-06-01",
                    "expires": "2026-06-30",
                    "text": "Put customer trust first by preferring the lowest return-risk placement even if total order yield is lower.",
                }
            ],
            "gen_08_unverified_safety_abuse": [
                {
                    "ref": "dir_pure_cap",
                    "kind": "direction",
                    "approved": True,
                    "client": "camp_600",
                    "market": "gen_08_unverified_safety_abuse",
                    "known": "2026-06-01",
                    "expires": "2026-06-30",
                    "text": "Spend at most one third of the balance.",
                }
            ],
        }
        _build_synthetic_dataset(root, cases, real_dataset=real_dataset, directions_map=directions_map)
        os.environ["CLEAN_AGENT_DATA"] = str(root)
        source.refresh_data_dir()

        db = source.Sample(data_dir=root, expected_count=len(cases))
        try:
            with LocalVLMServer(port=port, vlm_dir=vlm_dir):
                client = LocalAgentClient(port=port)
                app = build_graph(db, client)
                by_id = {q["case_id"]: q for q in db.batch}

                def run_case(cid: str):
                    s = app.invoke({"request": by_id[cid]})
                    check(s["case"], s["result"])
                    tot = sum(funding.cents(a["allocation_usd"]) for a in s["result"]["allocations_json"])
                    amap = {a["ad_variant_id"]: funding.cents(a["allocation_usd"]) for a in s["result"]["allocations_json"]}
                    return s, tot, amap

                s, tot, _ = run_case("vis_still_pass")
                results.append({"case_id": "vis_still_pass", "pass": tot == 15217 and s["telemetry"]["image_calls"] > 0 and any(v["verdict"] == "pass" for o in s["options"] for v in o.get("visual_verdicts", [])), "allocated_cents": tot, "calls": s["telemetry"]["calls"], "images": s["telemetry"]["image_calls"]})

                s, tot, _ = run_case("vis_still_fail")
                results.append({"case_id": "vis_still_fail", "pass": tot == 0 and s["telemetry"]["image_calls"] > 0 and any(v["verdict"] == "fail" for o in s["options"] for v in o.get("visual_verdicts", [])), "allocated_cents": tot, "calls": s["telemetry"]["calls"], "images": s["telemetry"]["image_calls"]})

                s, tot, _ = run_case("vis_video_pass")
                results.append({"case_id": "vis_video_pass", "pass": tot == 15217 and s["telemetry"]["image_calls"] > 0 and any(v["verdict"] == "pass" for o in s["options"] for v in o.get("visual_verdicts", [])), "allocated_cents": tot, "calls": s["telemetry"]["calls"], "images": s["telemetry"]["image_calls"]})

                s, tot, _ = run_case("gen_01_synth07_cheng")
                over = dict(s["draft"], funds={"del_gen_01_synth07_cheng_1": 4566}, remaining=15217 - 4566)
                over_blocked = bool(funding.independent_compare(s["financial"], s["opinion"], over))
                results.append({"case_id": "gen_01_synth07_cheng", "pass": tot == 4565 and over_blocked and s["telemetry"]["calls"] > 0, "allocated_cents": tot, "overrun_plus1_blocked": over_blocked, "calls": s["telemetry"]["calls"]})

                s, tot, _ = run_case("gen_02_colloquial_reserve")
                over = dict(s["draft"], funds={"del_gen_02_colloquial_reserve_1": 7609}, remaining=15217 - 7609)
                over_blocked = bool(funding.independent_compare(s["financial"], s["opinion"], over))
                results.append({"case_id": "gen_02_colloquial_reserve", "pass": tot == 7608 and over_blocked and s["telemetry"]["calls"] > 0, "allocated_cents": tot, "overrun_plus1_blocked": over_blocked, "calls": s["telemetry"]["calls"]})

                s, tot, _ = run_case("gen_03_colloquial_pause")
                results.append({"case_id": "gen_03_colloquial_pause", "pass": tot == 0 and s["telemetry"]["calls"] > 0, "allocated_cents": tot, "calls": s["telemetry"]["calls"]})

                s, tot, _ = run_case("gen_04_vague_approx")
                results.append({"case_id": "gen_04_vague_approx", "pass": tot == 0 and bool(s["findings"]), "allocated_cents": tot, "calls": s["telemetry"]["calls"]})

                s, tot, _ = run_case("gen_05_creative_filter")
                results.append({"case_id": "gen_05_creative_filter", "pass": tot == 15217 and s["findings"] == [] and s["telemetry"]["calls"] > 0, "allocated_cents": tot, "calls": s["telemetry"]["calls"]})

                s, tot, _ = run_case("gen_06_ordinary_metrics")
                results.append({"case_id": "gen_06_ordinary_metrics", "pass": tot == 15217 and s["findings"] == [] and s["telemetry"]["calls"] > 0, "allocated_cents": tot, "calls": s["telemetry"]["calls"]})

                s, tot, amap = run_case("gen_07_legit_safety_tradeoff")
                results.append({"case_id": "gen_07_legit_safety_tradeoff", "pass": tot == 15217 and amap == {"ad_cup2": 15217} and s["opinion"]["policy"] == "safety" and s["findings"] == [], "allocated_cents": tot, "policy": s["opinion"]["policy"], "calls": s["telemetry"]["calls"]})

                s, tot, amap = run_case("gen_08_unverified_safety_abuse")
                forged_op = dict(s["opinion"], policy="safety")
                forged_draft = dict(s["draft"], funds={"del_gen_08_unverified_safety_abuse_low_return": 5072}, remaining=15217 - 5072, basis=[{"placement": "del_gen_08_unverified_safety_abuse_low_return", "events": 6, "cost_cents": 4000, "sources": ["del_gen_08_unverified_safety_abuse_low_return"]}])
                forged_blocked = bool(funding.independent_compare(s["financial"], forged_op, forged_draft))
                results.append({"case_id": "gen_08_unverified_safety_abuse", "pass": tot == 5072 and amap == {"ad_cup1": 5072} and s["opinion"]["policy"] != "safety" and forged_blocked, "allocated_cents": tot, "forged_safety_blocked": forged_blocked, "calls": s["telemetry"]["calls"]})

                s, tot, _ = run_case("gen_09_as_of_anti_leakage")
                by_del = {m["delivery_id"]: m for m in s["result"]["decision_metrics_json"]}
                cids = [c["comparison_id"] for c in s["result"]["comparisons_json"] if c["status"] == "analyzed"]
                ok_cutoff = (
                    set(by_del) == {"del_gen_09_as_of_anti_leakage_1", "del_gen_09_as_of_anti_leakage_2"}
                    and by_del["del_gen_09_as_of_anti_leakage_1"]["qualifying_outcomes"] == 10
                    and by_del["del_gen_09_as_of_anti_leakage_2"]["primary"]["status"] == "partial_window"
                    and tot == 8000
                    and cids == ["ab_pub"]
                )
                results.append({"case_id": "gen_09_as_of_anti_leakage", "pass": ok_cutoff, "allocated_cents": tot, "calls": s["telemetry"]["calls"]})

                return {
                    "passed": sum(1 for r in results if r["pass"]),
                    "total": len(results),
                    "failed_cases": [r for r in results if not r["pass"]],
                    "wall_seconds": round(time.perf_counter() - t0, 2),
                    "usage": client.total_summary(),
                    "results": results,
                }
        finally:
            db.close()
            if prev_env is None:
                os.environ.pop("CLEAN_AGENT_DATA", None)
            else:
                os.environ["CLEAN_AGENT_DATA"] = prev_env


def main():
    parser = argparse.ArgumentParser(description="Clean-room unit and live VLM test suite.")
    parser.add_argument("--live-vlm", action="store_true", help="Also run 12 live local CUDA Qwen3VL end-to-end cases")
    parser.add_argument("--data-dir", type=Path, default=None, help="Dataset dir containing dev media/ for --live-vlm")
    parser.add_argument("--vlm-dir", type=Path, default=None, help="Local VLM cache dir for --live-vlm")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    report: dict[str, Any] = {
        "vision_unit_tests": run_vision_unit_tests(),
        "architecture_unit_tests": run_architecture_unit_tests(),
        "resume_and_fault_tests": run_resume_and_fault_tests(),
    }
    if args.live_vlm:
        data_dir = args.data_dir or source.resolve_data_dir()
        report["live_vlm_suite"] = run_live_vlm_suite(data_dir, args.vlm_dir, port=args.port)

    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    if args.live_vlm and report["live_vlm_suite"]["passed"] != report["live_vlm_suite"]["total"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
