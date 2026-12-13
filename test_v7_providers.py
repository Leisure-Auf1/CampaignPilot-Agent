"""Unit & Mock-HTTP Test Suite for Hackrank v7 Universal Multimodal Provider Adapter & Thread Pool."""
from __future__ import annotations

import base64
import csv
import http.server
import io
import json
import os
from pathlib import Path
import socketserver
import sys
import tempfile
import threading
import unittest

from PIL import Image

PKG_DIR = Path(__file__).resolve().parent
for _p in (str(PKG_DIR), str(PKG_DIR / "guardrails")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import llm_runtime
import main as batch_main


def _sample_b64_jpeg() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (200, 40, 20)).save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _MockHTTPServer:
    def __init__(self, handler_fn):
        self.requests_seen: list[dict] = []
        self._lock = threading.Lock()
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length).decode("utf-8", "replace")
                body_json = json.loads(raw_body) if raw_body else {}
                rec = {
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body_json,
                }
                with parent._lock:
                    parent.requests_seen.append(rec)
                    call_num = len(parent.requests_seen)
                status, resp_obj = handler_fn(rec, call_num)
                payload = json.dumps(resp_obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):
                pass

        class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        self._srv = _ThreadedServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._srv.server_address[1]}"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._srv.shutdown()
        self._srv.server_close()


class TestV7Providers(unittest.TestCase):
    def test_openai_dashscope_thinking_off_and_rf_fallback(self):
        """DashScope sets enable_thinking=False and retries cleanly when HTTP 400 rejects response_format."""
        def handler(rec, n):
            if n == 1:
                return 400, {"error": {"message": "response_format not supported"}}
            return 200, {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"ok": true, "verdict": "pass"}'},
                    }
                ],
                "usage": {"prompt_tokens": 42, "completion_tokens": 11},
            }

        with _MockHTTPServer(handler) as srv:
            cfg = llm_runtime.ProviderConfig(
                provider="dashscope",
                api_style="openai",
                model="qwen3.8-flash",
                base_url=srv.base_url,
                api_key="test-dashscope-secret-999999",
                enable_thinking_off=True,
            )
            client = llm_runtime.UniversalMultimodalClient(cfg, retry_base_delay_s=0.01)
            client.begin_case("case_ds")
            out = client.chat_json(
                role="test_role",
                system_prompt="Return JSON.",
                user_text="Check image.",
                schema={"type": "object", "properties": {"ok": {"type": "boolean"}}},
                images=[("img1.jpg", _sample_b64_jpeg())],
            )
            self.assertEqual(out, {"ok": True, "verdict": "pass"})
            self.assertEqual(len(srv.requests_seen), 2)
            req1, req2 = srv.requests_seen
            self.assertEqual(req1["path"], "/chat/completions")
            self.assertIs(req1["body"].get("enable_thinking"), False)
            self.assertIn("response_format", req1["body"])
            self.assertNotIn("response_format", req2["body"])
            # Multimodal image_url format verified
            user_parts = req2["body"]["messages"][1]["content"]
            self.assertTrue(any(p.get("type") == "image_url" for p in user_parts))
            summ = client.case_summary("case_ds")
            self.assertEqual(summ["provider"], "dashscope")
            self.assertEqual(summ["ok_calls"], 1)
            self.assertEqual(summ["retry_calls"], 1)
            self.assertEqual(summ["image_calls"], 2)  # 1 failed format + 1 ok

    def test_gemini_native_rest_multimodal(self):
        """Gemini native REST translates systemInstruction, inlineData, x-goog-api-key, and responseMimeType."""
        def handler(rec, n):
            return 200, {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"parts": [{"text": '```json\n{"scene":"red box"}\n```'}]},
                    }
                ],
                "usageMetadata": {"promptTokenCount": 55, "candidatesTokenCount": 14},
            }

        with _MockHTTPServer(handler) as srv:
            cfg = llm_runtime.ProviderConfig(
                provider="gemini",
                api_style="gemini",
                model="gemini-2.5-flash",
                base_url=srv.base_url,
                api_key="AIzaSyDummyGeminiTestKey123456",
            )
            client = llm_runtime.UniversalMultimodalClient(cfg, retry_base_delay_s=0.01)
            client.begin_case("case_gem")
            out = client.ask_json(
                role="vision_describe",
                system_prompt="Describe frame.",
                user_text="Inspect pixels.",
                schema={"type": "object", "properties": {"scene": {"type": "string"}}},
                images=[("frame.jpg", _sample_b64_jpeg())],
            )
            self.assertEqual(out, {"scene": "red box"})
            req = srv.requests_seen[0]
            self.assertEqual(req["path"], "/models/gemini-2.5-flash:generateContent")
            self.assertEqual(req["headers"].get("x-goog-api-key"), "AIzaSyDummyGeminiTestKey123456")
            self.assertIn("systemInstruction", req["body"])
            self.assertEqual(req["body"]["generationConfig"]["responseMimeType"], "application/json")
            parts = req["body"]["contents"][0]["parts"]
            self.assertTrue(any("inlineData" in p for p in parts))
            summ = client.case_summary("case_gem")
            self.assertEqual(summ["prompt_tokens"], 55)
            self.assertEqual(summ["completion_tokens"], 14)

    def test_anthropic_native_rest_multimodal(self):
        """Anthropic native REST translates system, x-api-key, anthropic-version, and base64 image source."""
        def handler(rec, n):
            return 200, {
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": '{"decision": "hold"}'}],
                "usage": {"input_tokens": 71, "output_tokens": 9},
            }

        with _MockHTTPServer(handler) as srv:
            cfg = llm_runtime.ProviderConfig(
                provider="anthropic",
                api_style="anthropic",
                model="claude-3-5-haiku-latest",
                base_url=srv.base_url,
                api_key="mock-test-key-0001",
            )
            client = llm_runtime.UniversalMultimodalClient(cfg, retry_base_delay_s=0.01)
            client.begin_case("case_ant")
            out = client.ask_json(
                role="strategy_agent",
                system_prompt="Decide hold or fund.",
                user_text="Inspect.",
                schema={"type": "object", "properties": {"decision": {"type": "string"}}},
                images=[("banner.jpg", _sample_b64_jpeg())],
            )
            self.assertEqual(out, {"decision": "hold"})
            req = srv.requests_seen[0]
            self.assertEqual(req["path"], "/messages")
            self.assertEqual(req["headers"].get("x-api-key"), "mock-test-key-0001")
            self.assertEqual(req["headers"].get("anthropic-version"), "2023-06-01")
            self.assertIn("system", req["body"])
            content = req["body"]["messages"][0]["content"]
            img_parts = [p for p in content if p.get("type") == "image"]
            self.assertEqual(len(img_parts), 1)
            self.assertEqual(img_parts[0]["source"]["type"], "base64")
            summ = client.case_summary("case_ant")
            self.assertEqual(summ["prompt_tokens"], 71)
            self.assertEqual(summ["completion_tokens"], 9)

    def test_pi_models_json_cmd_resolver_and_secret_scrubbing(self):
        """Pi models.json !command resolves secret in memory and scrubs it from all errors/repr/telemetry."""
        fake_secret = "mock-super-secret-pi-token-987654321"
        with tempfile.TemporaryDirectory(prefix="v7_pi_test_") as td:
            pi_path = Path(td) / "models.json"
            py_cmd = f'!{sys.executable} -c "print(\'{fake_secret}\')"'
            pi_cfg = {
                "providers": {
                    "aliyun-test": {
                        "baseUrl": "http://127.0.0.1:9/compatible-mode/v1",
                        "api": "openai-completions",
                        "apiKey": py_cmd,
                        "models": [{"id": "qwen3.8-flash"}],
                    }
                }
            }
            pi_path.write_text(json.dumps(pi_cfg), encoding="utf-8")

            resolved = llm_runtime.load_pi_models_config(pi_path, pi_provider="aliyun-test", model_override="qwen3.8-flash")
            self.assertEqual(resolved.api_key, fake_secret)
            self.assertNotIn(fake_secret, repr(resolved))
            self.assertTrue(resolved.enable_thinking_off)

            # Echoing secret back in HTTP 401 body MUST be scrubbed from exception & telemetry!
            def err_handler(rec, n):
                return 401, {"error": f"Invalid key {fake_secret} in Authorization header"}

            with _MockHTTPServer(err_handler) as srv:
                resolved.base_url = srv.base_url
                client = llm_runtime.UniversalMultimodalClient(resolved, max_retries=1, retry_base_delay_s=0.01)
                client.begin_case("case_scrub")
                with self.assertRaises(llm_runtime.LocalRuntimeError) as ctx:
                    client.ask_json(
                        role="test_scrub",
                        system_prompt="JSON",
                        user_text="hi",
                        schema={"type": "object"},
                    )
                self.assertNotIn(fake_secret, str(ctx.exception))
                self.assertIn("[REDACTED]", str(ctx.exception))
                self.assertNotIn(fake_secret, json.dumps([r.to_dict() for r in client.records]))

    def test_http_429_retry_backoff(self):
        """Transient HTTP 429 retries with backoff and succeeds on attempt 3."""
        def handler(rec, n):
            if n < 3:
                return 429, {"error": "rate_limit_exceeded"}
            return 200, {
                "choices": [{"finish_reason": "stop", "message": {"content": '{"attempt_ok": 3}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }

        with _MockHTTPServer(handler) as srv:
            cfg = llm_runtime.ProviderConfig(
                provider="openai",
                api_style="openai",
                model="gpt-4o-mini",
                base_url=srv.base_url,
                api_key="mock-test-key-0002",
            )
            client = llm_runtime.UniversalMultimodalClient(cfg, max_retries=4, retry_base_delay_s=0.01)
            client.begin_case("case_429")
            out = client.ask_json(
                role="retry_test",
                system_prompt="JSON",
                user_text="hi",
                schema={"type": "object"},
            )
            self.assertEqual(out, {"attempt_ok": 3})
            self.assertEqual(len(srv.requests_seen), 3)
            summ = client.case_summary("case_429")
            self.assertEqual(summ["ok_calls"], 1)
            self.assertEqual(summ["retry_calls"], 2)

    def test_workers_4_ordered_csv_and_resume(self):
        """--workers 4 produces exact input case_id order in output.csv and cleanly supports --resume."""
        import source
        dataset_dir = source._find_dataset_upward(PKG_DIR) or source._find_dataset_upward(Path.cwd())
        if dataset_dir is None or not (dataset_dir / "sample_marketing_requests.csv").is_file():
            self.skipTest("Local dataset directory not present")

        # Run 6 real dev cases in tools_only mode with workers=4, then interrupt & resume
        with tempfile.TemporaryDirectory(prefix="v7_workers_test_") as td:
            root = Path(td)
            req_csv = root / "mini_requests.csv"
            with (dataset_dir / "sample_marketing_requests.csv").open("r", encoding="utf-8-sig", newline="") as fin:
                reader = list(csv.reader(fin))
            header, data_rows = reader[0], reader[1:7]
            expected_ids = [r[0] for r in data_rows]
            with req_csv.open("w", encoding="utf-8", newline="") as fout:
                w = csv.writer(fout, lineterminator="\n")
                w.writerow(header)
                w.writerows(data_rows)

            out_dir = root / "run_w4"
            summary1 = batch_main.run_batch(
                out_dir,
                requests_path=req_csv,
                data_dir=dataset_dir,
                mode="tools_only",
                workers=4,
            )
            self.assertEqual(summary1["total_cases"], 6)
            self.assertEqual(summary1["contract_pass"], 6)
            self.assertEqual(summary1["workers"], 4)

            with (out_dir / "output.csv").open("r", encoding="utf-8", newline="") as f:
                out_ids = [r["case_id"] for r in csv.DictReader(f)]
            self.assertEqual(out_ids, expected_ids)

            # Truncate progress.jsonl to first 3 lines + a corrupted trailing line, then --resume with workers=4
            prog = out_dir / "progress.jsonl"
            lines = prog.read_text(encoding="utf-8").splitlines()
            prog.write_text("\n".join(lines[:3]) + '\n{"case_id":"broken_partial', encoding="utf-8")

            summary2 = batch_main.run_batch(
                out_dir,
                requests_path=req_csv,
                data_dir=dataset_dir,
                mode="tools_only",
                workers=4,
                resume=True,
            )
            self.assertEqual(summary2["usage"]["resumed_cases"], 3)
            self.assertEqual(summary2["usage"]["newly_executed_cases"], 3)
            self.assertEqual(summary2["output_csv_sha256"], summary1["output_csv_sha256"])

    def test_llm_intent_ignores_experiment_per_arm_price_quote(self):
        """Per-arm experiment pricing quotes must never be misread as wallet reserve ceilings in the LLM bridge."""
        import funding

        quote = "The release-notes team can reserve an experiment at $25 of media for each arm."
        case = {
            "request": {
                "case_id": "ut_arm_price",
                "as_of": "2026-11-22",
                "budget_usd": "20",
                "question": f"Book mature ads up to cap. {quote}",
            },
            "notes": [],
        }
        fin = {"wallet": 2000, "options": ["d1"], "ledger": [{"total": 2000, "limits": {"d1": 2000}}]}
        rule = {"ceiling": 2000, "limits": {"d1": 2000}, "constraints": [], "policy": "efficiency"}
        intent = {
            "source": "local_llm_agent",
            "budget_kind": "reserve",
            "budget_value_type": "usd",
            "usd_amount": "25",
            "budget_base": "implicit",
            "is_approximate": False,
            "verbatim_budget_quote": quote,
        }
        out_rule, note = funding._integrate_llm_budget_intent(fin, rule, case, intent)
        self.assertEqual(out_rule["ceiling"], 2000)
        self.assertFalse(note["llm_budget_applied"])
        self.assertEqual(note["llm_budget_action"], "ignored_experiment_arm_price")


if __name__ == "__main__":
    unittest.main(verbosity=2)
