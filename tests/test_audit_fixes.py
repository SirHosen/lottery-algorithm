"""Regression tests for full-audit fixes across ledger, parser, CSV, stats, model, web, and CLI."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

import src.ledger as ledger
import src.model as model
import src.parser as parser
import src.stats_math as sm
from src.integrated import load_research_csv
from src.model import ModelConfig, fit_forecast, run_full_backtest_suite
from src.parser import DEFAULT_DATA_PATH, add_record, load_records
from src.randomness import run_randomness_analysis
from src.web import _compute_regime_blocks, create_server

ROOT = Path(__file__).resolve().parents[1]


class TestAuditFixes(unittest.TestCase):
    def test_ledger_read_and_verify_create_no_lock_side_effects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_ledger = Path(tmp) / "nonexistent_dir" / "prediction_ledger.jsonl"
            detail = ledger.verify_ledger_chain_detail(missing_ledger)
            self.assertTrue(detail["valid"])
            self.assertFalse(detail["exists"])
            self.assertEqual(detail["events"], 0)
            self.assertTrue(ledger.verify_ledger_chain(missing_ledger))
            self.assertEqual(ledger.load_ledger(missing_ledger), [])
            summary = ledger.summarize_ledger(missing_ledger)
            self.assertTrue(summary["chain_valid"])
            self.assertIsNone(summary["ledger_error"])
            self.assertFalse(missing_ledger.parent.exists())

    def test_ledger_retry_resolve_by_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.jsonl"
            records = load_records(DEFAULT_DATA_PATH)
            fc = fit_forecast(records, ModelConfig("Retry audit"))
            locked = ledger.lock_prediction(fc, data_path=DEFAULT_DATA_PATH, ledger_path=ledger_path)
            self.assertEqual(locked["status"], "PENDING")
            count = ledger.resolve_ledger_for_target(fc.next_periode, "6120", ledger_path=ledger_path)
            self.assertEqual(count, 1)
            summary = ledger.summarize_ledger(ledger_path)
            self.assertEqual(summary["resolved_count"], 1)
            self.assertEqual(summary["pending_count"], 0)
            self.assertTrue(summary["chain_valid"])
            # Resolve ulang tidak menggandakan event karena sudah RESOLVED
            self.assertEqual(ledger.resolve_ledger_for_target(fc.next_periode, "6120", ledger_path=ledger_path), 0)

    def test_add_record_rejects_malformed_lines_instead_of_dropping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_copy = Path(tmp) / "rekap.md"
            shutil.copy2(DEFAULT_DATA_PATH, data_copy)
            with data_copy.open("a", encoding="utf-8") as handle:
                handle.write("\nBARIS_RUSAK_TANPA_KOLOM\n")
            before_bytes = data_copy.read_bytes()
            with self.assertRaises(ValueError):
                add_record("1234", path=data_copy)
            self.assertEqual(data_copy.read_bytes(), before_bytes)

    def test_load_research_csv_sorts_newest_first_and_validates_format(self) -> None:
        newest_first = (
            "draw_id,draw_datetime,source,format,result_string,rules_version,mechanism,collected_at,notes\n"
            "D2,2026-01-02T20:00:00+07:00,synthetic,2D,12,v1,rng_perangkat_lunak,2026-01-02T21:00:00+07:00,\n"
            "D1,2026-01-01T20:00:00+07:00,synthetic,2D,01,v1,rng_perangkat_lunak,2026-01-01T21:00:00+07:00,\n"
        )
        bad_format = (
            "draw_id,draw_datetime,source,format,result_string,rules_version,mechanism,collected_at,notes\n"
            "D1,2026-01-01T20:00:00+07:00,synthetic,2DDd,01,v1,rng_perangkat_lunak,2026-01-01T21:00:00+07:00,\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            fp1 = Path(tmp) / "nf.csv"
            fp1.write_text(newest_first, encoding="utf-8")
            loaded = load_research_csv(fp1)
            self.assertEqual([r.draw_id for r in loaded], ["D1", "D2"])
            self.assertEqual([r.result_string for r in loaded], ["01", "12"])

            fp2 = Path(tmp) / "bad.csv"
            fp2.write_text(bad_format, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_research_csv(fp2)

    def test_stats_math_strict_input_validation(self) -> None:
        with self.assertRaises(ValueError):
            sm.wilson_interval(11, 10)
        with self.assertRaises(ValueError):
            sm.wilson_interval(-1, 10)
        with self.assertRaises(ValueError):
            sm.beta_credible_interval(0.0, 1.0)
        with self.assertRaises(ValueError):
            sm.beta_credible_interval(1.0, 1.0, level=1.0)
        with self.assertRaises(ValueError):
            sm.chi2_power(0.1, 100, df=0)
        with self.assertRaises(ValueError):
            sm.sample_size_chi2_power(0.1, target_power=1.0)
        with self.assertRaises(ValueError):
            sm.sample_size_two_sided_prop(0.0, 0.1)
        with self.assertRaises(ValueError):
            sm.brier_score_multiclass([0.5, 0.5], 2)
        with self.assertRaises(ValueError):
            sm.brier_score_multiclass([0.5, 0.2], 0)
        with self.assertRaises(ValueError):
            sm.bh_adjust([0.05, float("nan")])
        with self.assertRaises(ValueError):
            sm.bonferroni_adjust([1.5])
        with self.assertRaises(ValueError):
            sm.holm_adjust([-0.1])

    def test_model_strict_config_and_start_index(self) -> None:
        records = load_records(DEFAULT_DATA_PATH)
        with self.assertRaises(ValueError):
            fit_forecast(records, ModelConfig(decay=0.0))
        with self.assertRaises(ValueError):
            fit_forecast(records, ModelConfig(decay=1.5))
        with self.assertRaises(ValueError):
            fit_forecast(records, ModelConfig(alpha_global=0.0))
        with self.assertRaises(ValueError):
            fit_forecast(records, ModelConfig(m_pos=-5.0))
        with self.assertRaises(ValueError):
            fit_forecast(records, ModelConfig(m_p01=float("inf")))

        # Explicit high start_index must NOT be silently rewritten to 10
        bt = run_full_backtest_suite(records, start_index=240, alpha_mix=0.05)
        self.assertEqual(bt.start_index, 240)
        self.assertEqual(bt.n_evaluated, len(records) - 240)
        with self.assertRaises(ValueError):
            run_full_backtest_suite(records, start_index=len(records))

    def test_randomness_gof_uses_distinct_seeds(self) -> None:
        records = load_records(DEFAULT_DATA_PATH)[:30]
        seen_seeds: list[int] = []
        orig = sm.chi2_gof_auto

        def spy(*args, **kwargs):
            seen_seeds.append(int(kwargs["seed"]))
            return orig(*args, **kwargs)

        with patch("src.randomness.chi2_gof_auto", side_effect=spy):
            run_randomness_analysis(records, mc_runs=20, perm_runs=20, seed=42)
        self.assertGreater(len(seen_seeds), 5)
        self.assertEqual(len(seen_seeds), len(set(seen_seeds)))

    def test_regime_drift_uses_two_sample_shift_not_high_recent_p(self) -> None:
        records = load_records(DEFAULT_DATA_PATH)
        regime = _compute_regime_blocks(records, block_size=20)
        self.assertIn("shift_012_z", regime)
        self.assertIn("shift_012_p", regime)
        self.assertIn("prior_012", regime)
        self.assertEqual(regime["drift_alert"], regime["shift_012_p"] < 0.05)

    def test_web_api_strict_validation_headers_origin_and_corrupt_ledger_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_copy = Path(tmp) / "rekap.md"
            ledger_path = Path(tmp) / "ledger.jsonl"
            shutil.copy2(DEFAULT_DATA_PATH, data_copy)
            ledger_path.write_text("CORRUPT_JSON\n", encoding="utf-8")

            server = create_server(data_path=data_copy, host="127.0.0.1", port=0, ledger_path=ledger_path)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                # Invalid mode, m_pos=inf, invalid ev format must return HTTP 400
                for route in (
                    "/api/overview?mode=invalid",
                    "/api/overview?m_pos=inf",
                    "/api/ev?format=bad&prob=0.01&payout=70",
                ):
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        opener.open(base + route, timeout=10)
                    self.assertEqual(ctx.exception.code, 400)
                    ctx.exception.close()

                # Overview degrades gracefully on corrupt ledger & includes security headers
                with opener.open(base + "/api/overview?mode=bma", timeout=15) as resp:
                    headers = {k.lower(): v for k, v in resp.headers.items()}
                    self.assertEqual(headers.get("x-content-type-options"), "nosniff")
                    self.assertEqual(headers.get("x-frame-options"), "DENY")
                    self.assertIn("content-security-policy", headers)
                    ov = json.loads(resp.read().decode("utf-8"))
                    self.assertFalse(ov["ledger_summary"]["chain_valid"])
                    self.assertIsNotNone(ov["ledger_summary"]["ledger_error"])

                # Add refuses to write while ledger is corrupt (prevents split-brain)
                before_len = len(load_records(data_copy))
                req_add = urllib.request.Request(
                    base + "/api/add",
                    data=json.dumps({"result": "1234", "mode": "bma"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    opener.open(req_add, timeout=10)
                self.assertEqual(ctx.exception.code, 400)
                ctx.exception.close()
                self.assertEqual(len(load_records(data_copy)), before_len)

                # Foreign Origin rejected on POST
                req_csrf = urllib.request.Request(
                    base + "/api/eval",
                    data=json.dumps({"result": "1234"}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    opener.open(req_csrf, timeout=10)
                self.assertEqual(ctx.exception.code, 403)
                ctx.exception.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_cli_research_predict_default_decay_1_and_save_plan(self) -> None:
        csv_text = (
            "draw_id,draw_datetime,source,format,result_string,rules_version,mechanism,collected_at,notes\n"
            "D2,2026-01-02T20:00:00+07:00,synthetic,2D,12,v1,rng_perangkat_lunak,2026-01-02T21:00:00+07:00,\n"
            "D1,2026-01-01T20:00:00+07:00,synthetic,2D,01,v1,rng_perangkat_lunak,2026-01-01T21:00:00+07:00,\n"
            "D3,2026-01-03T20:00:00+07:00,synthetic,2D,23,v1,rng_perangkat_lunak,2026-01-03T21:00:00+07:00,\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "res.csv"
            out = Path(tmp) / "out.json"
            plan_path = Path(tmp) / "plan.json"
            src.write_text(csv_text, encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "main.py"),
                    "predict",
                    "--research-data",
                    str(src),
                    "--top",
                    "2",
                    "--mc-runs",
                    "50",
                    "--seed",
                    "77",
                    "--save-plan",
                    str(plan_path),
                    "--json-out",
                    str(out),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(out.read_text(encoding="utf-8"))
            repro = payload["report"]["sections"]["reproducibility"]
            self.assertEqual(repro["decay"], 1.0)
            self.assertEqual(repro["seed"], 77)
            self.assertTrue(plan_path.exists())
            saved_plan = json.loads(plan_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_plan["plan"]["seed"], 77)
            self.assertEqual(saved_plan["plan"]["mc_runs"], 50)

    def test_cli_ledger_and_verify_work_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_data = Path(tmp) / "rekap.md"
            shutil.copy2(DEFAULT_DATA_PATH, fake_data)
            for extra in ([], ["--verify"]):
                proc = subprocess.run(
                    [sys.executable, str(ROOT / "main.py"), "--data", str(fake_data), "ledger", *extra],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertFalse((Path(tmp) / "prediction_ledger.jsonl.lock").exists())


if __name__ == "__main__":
    unittest.main()
