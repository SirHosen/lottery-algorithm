"""Automated tests untuk parser, matematika statistik, analisis keacakan, dan model probabilistik."""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from src.model import ModelConfig, evaluate_draw, fit_forecast, run_walk_forward_backtest
from src.parser import DEFAULT_DATA_PATH, add_record, load_records, validate_result
from src.randomness import run_randomness_analysis
from src.stats_math import binom_cdf, binom_sf, chi2_sf, classify_pattern, shannon_entropy_bits
from src.web import create_server


class TestAlgoritmaAngka(unittest.TestCase):
    def test_validate_result(self) -> None:
        self.assertEqual(validate_result("0529"), "0529")
        self.assertEqual(validate_result(" 3107 "), "3107")
        with self.assertRaises(ValueError):
            validate_result("123")
        with self.assertRaises(ValueError):
            validate_result("12345")
        with self.assertRaises(ValueError):
            validate_result("12a4")

    def test_load_records(self) -> None:
        records = load_records(DEFAULT_DATA_PATH)
        self.assertGreaterEqual(len(records), 170)
        self.assertEqual(records[0].periode, 243)
        self.assertEqual(records[0].result, "1714")
        # Pastikan berurutan kronologis tanpa celah
        for i in range(1, len(records)):
            self.assertEqual(records[i].periode, records[i - 1].periode + 1)

    def test_stats_math_exactness(self) -> None:
        # Chi-square df=2 memiliki survival function eksak exp(-x/2)
        for x in (0.5, 2.0, 5.9914645471, 13.815510558):
            import math
            self.assertAlmostEqual(chi2_sf(x, 2), math.exp(-x / 2.0), places=9)
        # Binomial sf + cdf - pmf == 1
        self.assertAlmostEqual(binom_sf(0, 10, 0.3), 1.0, places=10)
        self.assertAlmostEqual(binom_cdf(10, 10, 0.3), 1.0, places=10)
        self.assertAlmostEqual(shannon_entropy_bits([0.25, 0.25, 0.25, 0.25]), 2.0, places=10)
        self.assertIn("ABAB (2D-kembar)", classify_pattern((1, 3, 1, 3)))
        self.assertIn("AAAA (4-kembar)", classify_pattern((2, 2, 2, 2)))
        self.assertIn("URUT-4D", classify_pattern((4, 3, 2, 1)))

    def test_forecast_normalization_and_consistency(self) -> None:
        records = load_records(DEFAULT_DATA_PATH)
        for cfg in (
            ModelConfig(m_pos=None, use_structural=False, decay=1.0),
            ModelConfig(m_pos=100.0, use_structural=True, decay=1.0),
            ModelConfig(m_pos=100.0, use_structural=True, decay=0.99),
        ):
            fc = fit_forecast(records, config=cfg)
            self.assertEqual(len(fc.probs_4d), 10000)
            self.assertAlmostEqual(sum(fc.probs_4d), 1.0, places=10)
            self.assertTrue(all(p > 0.0 for p in fc.probs_4d))
            for pos in range(4):
                self.assertAlmostEqual(sum(fc.pos_probs[pos]), 1.0, places=10)
            self.assertAlmostEqual(sum(fc.head_2d_probs), 1.0, places=10)
            self.assertAlmostEqual(sum(fc.tail_2d_probs), 1.0, places=10)
            self.assertEqual(fc.next_periode, records[-1].periode + 1)

    def test_randomness_detects_non_uniformity(self) -> None:
        records = load_records(DEFAULT_DATA_PATH)
        rep = run_randomness_analysis(records, mc_runs=200, perm_runs=100, seed=42)
        self.assertFalse(rep.verdict_is_uniform)
        self.assertFalse(rep.verdict_is_deterministic)
        self.assertLess(rep.global_p, 1e-6)
        self.assertLess(rep.bigram_p, 1e-6)

    def test_walk_forward_beats_uniform(self) -> None:
        records = load_records(DEFAULT_DATA_PATH)
        summaries = run_walk_forward_backtest(records, start_index=40)
        uniform_bits = summaries[0].avg_bits
        best_model = summaries[-1]
        self.assertLess(best_model.avg_bits, uniform_bits)
        self.assertGreater(best_model.top4d_1000, 0.20)  # > 2x acak (10%)

    def test_add_record_roundtrip_on_temp_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_file = Path(tmpdir) / "rekap angka.md"
            shutil.copy2(DEFAULT_DATA_PATH, tmp_file)

            before = load_records(tmp_file)
            expected_next = before[-1].periode + 1
            ev = evaluate_draw(before, "6120")
            self.assertEqual(ev.target_periode, expected_next)
            self.assertTrue(1 <= ev.rank_4d <= 10000)

            added = add_record("6120", path=tmp_file, tanggal="18 Dec 2026", hari="Jumat")
            self.assertEqual(added.periode, expected_next)
            self.assertEqual(added.pasaran, f"GWIN - {expected_next}")

            after = load_records(tmp_file)
            self.assertEqual(len(after), len(before) + 1)
            self.assertEqual(after[-1].result, "6120")
            self.assertEqual(after[-1].periode, expected_next)

            # Duplikat periode manual harus ditolak tanpa merusak file
            with self.assertRaises(ValueError):
                add_record("9999", path=tmp_file, pasaran=f"GWIN - {expected_next}")
            self.assertEqual(len(load_records(tmp_file)), len(after))

    def test_web_dashboard_api_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_file = Path(tmpdir) / "rekap angka.md"
            shutil.copy2(DEFAULT_DATA_PATH, tmp_file)
            initial_count = len(load_records(tmp_file))

            server = create_server(data_path=tmp_file, host="127.0.0.1", port=0)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            base = f"http://127.0.0.1:{port}"
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                # 1. Static files
                for route, needle in (
                    ("/", "ALGORITMA ANGKA"),
                    ("/static/styles.css", "--bg-canvas"),
                    ("/static/app.js", "loadOverview"),
                ):
                    with opener.open(base + route, timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        body = resp.read().decode("utf-8")
                        self.assertIn(needle, body)

                # 2. Overview API
                with opener.open(base + "/api/overview?decay=0.99&m_pos=100", timeout=10) as resp:
                    ov = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(ov["meta"]["n_records"], initial_count)
                    self.assertEqual(len(ov["forecast"]["pos_ranked"]), 4)
                    self.assertEqual(len(ov["forecast"]["tail_2d_matrix"]), 10)
                    self.assertGreater(len(ov["forecast"]["top_4d_all"]), 20)
                    self.assertIn("regime", ov["randomness"])
                    self.assertIn("shift_stats", ov["randomness"])
                    self.assertEqual(len(ov["randomness"]["shift_stats"]["shifts"]), 4)
                    self.assertTrue(ov["meta"]["next_jam"].endswith(":15"))

                # 3. Lookup & Eval API
                with opener.open(base + "/api/lookup?number=6102", timeout=5) as resp:
                    lk = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(lk["result"], "6102")
                    self.assertTrue(1 <= lk["rank_4d"] <= 10000)

                req_eval = urllib.request.Request(
                    base + "/api/eval",
                    data=json.dumps({"result": "2121", "decay": 0.99}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req_eval, timeout=5) as resp:
                    ev = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(ev["result"], "2121")
                self.assertEqual(len(load_records(tmp_file)), initial_count)

                # 4. Add API (persists to temp file & recalculates next period)
                req_add = urllib.request.Request(
                    base + "/api/add",
                    data=json.dumps({"result": "6102", "decay": 0.99}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req_add, timeout=10) as resp:
                    added = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(added["saved"]["result"], "6102")
                    self.assertEqual(added["overview"]["meta"]["n_records"], initial_count + 1)

                # 5. Backtest API
                with opener.open(base + "/api/backtest?start=40", timeout=15) as resp:
                    bt = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(len(bt["models"]), 5)

                # 6. Validation & security error handling (HTTP 400 / 403)
                for bad_req, expected_code in (
                    (
                        urllib.request.Request(
                            base + "/api/eval",
                            data=json.dumps({"result": "99"}).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        ),
                        400,
                    ),
                    (
                        urllib.request.Request(
                            base + "/api/eval",
                            data=b"[]",
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        ),
                        400,
                    ),
                    (urllib.request.Request(base + "/api/overview?decay=nan"), 400),
                    (urllib.request.Request(base + "/static/../main.py"), 403),
                ):
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        opener.open(bad_req, timeout=5)
                    self.assertEqual(ctx.exception.code, expected_code)
                    ctx.exception.close()

                # 7. Schedule anchor tetap stabil walau tanggal input berganti hari (rollover)
                req_rollover = urllib.request.Request(
                    base + "/api/add",
                    data=json.dumps({"result": "2121", "tanggal": "19 Dec 2026", "hari": "Sabtu"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req_rollover, timeout=10) as resp:
                    ro = json.loads(resp.read().decode("utf-8"))
                    # Setelah 413 (17:15) + 414 (18:15) + 415 (19:15) -> tetap 19:15, bukan reset 00:15!
                    self.assertEqual(ro["overview"]["meta"]["last_jam"], "19:15")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
