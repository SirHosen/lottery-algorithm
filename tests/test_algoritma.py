"""Automated tests komprehensif untuk ALGORITMA ANGKA v2.0 (standar Audit Edisi 2.0)."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from src.ledger import lock_prediction, resolve_ledger_for_draw, summarize_ledger
from src.model import (
    ModelConfig,
    evaluate_draw,
    evaluate_draw_with_forecast,
    fit_adaptive_bma,
    fit_forecast,
    run_full_backtest_suite,
    run_walk_forward_backtest,
)
from src.parser import DEFAULT_DATA_PATH, add_record, audit_data_quality, load_records, validate_result
from src.randomness import run_randomness_analysis
from src.stats_math import (
    beta_credible_interval,
    bh_adjust,
    binom_cdf,
    binom_sf,
    birthday_repeat_prob,
    bonferroni_adjust,
    brier_score_multiclass,
    chi2_power,
    chi2_sf,
    classify_pattern,
    cohens_w,
    dirichlet_bayes_factor_01,
    exact_digit_sum_probs,
    expected_value_metrics,
    holm_adjust,
    ljung_box_test,
    mi_plugin_bias_bits,
    runs_test_binary,
    sample_size_chi2_power,
    sample_size_two_sided_prop,
    shannon_entropy_bits,
    wilson_interval,
)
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

    def test_load_records_and_data_quality(self) -> None:
        records = load_records(DEFAULT_DATA_PATH)
        self.assertGreaterEqual(len(records), 172)
        self.assertEqual(records[0].periode, 243)
        self.assertEqual(records[0].result, "1714")
        for i in range(1, len(records)):
            self.assertEqual(records[i].periode, records[i - 1].periode + 1)

        dq = audit_data_quality(DEFAULT_DATA_PATH)
        self.assertTrue(dq["quality_ok"])
        self.assertEqual(dq["n_records"], len(records))
        self.assertEqual(len(dq["sha256"]), 64)
        self.assertTrue(dq["all_length_4_digits"])
        self.assertGreater(dq["leading_zero_preserved_count"], 0)
        self.assertEqual(dq["period_gaps"], [])
        self.assertEqual(dq["malformed_lines"], [])

    def test_stats_math_edisi2_exactness(self) -> None:
        # Chi-square df=2 memiliki survival function eksak exp(-x/2)
        for x in (0.5, 2.0, 5.9914645471, 13.815510558):
            self.assertAlmostEqual(chi2_sf(x, 2), math.exp(-x / 2.0), places=9)
        self.assertAlmostEqual(binom_sf(0, 10, 0.3), 1.0, places=10)
        self.assertAlmostEqual(binom_cdf(10, 10, 0.3), 1.0, places=10)
        self.assertAlmostEqual(shannon_entropy_bits([0.25, 0.25, 0.25, 0.25]), 2.0, places=10)
        self.assertIn("ABAB (2D-kembar)", classify_pattern((1, 3, 1, 3)))
        self.assertIn("AAAA (4-kembar)", classify_pattern((2, 2, 2, 2)))
        self.assertIn("URUT-4D", classify_pattern((4, 3, 2, 1)))

        # Verifikasi Wilson 95% CI terhadap Contoh Bab 6.3 PDF (220/2000 -> [9.70%, 12.45%])
        w_lo, w_hi = wilson_interval(220, 2000)
        self.assertAlmostEqual(w_lo, 0.0970, places=3)
        self.assertAlmostEqual(w_hi, 0.1245, places=3)

        # Verifikasi Beta(221, 1781) credible interval Bab 8.4 PDF ([9.70%, 12.45%])
        b_lo, b_hi = beta_credible_interval(221, 1781, 0.95)
        self.assertAlmostEqual(b_lo, 0.0970, places=3)
        self.assertAlmostEqual(b_hi, 0.1245, places=3)

        # Verifikasi koreksi Bonferroni, Holm, BH (Latihan 11.6 #8 & Tabel 6.8 PDF)
        ex8 = [0.001, 0.008, 0.039, 0.041, 0.042, 0.060, 0.074, 0.205, 0.212, 0.216]
        bonf = bonferroni_adjust(ex8)
        holm = holm_adjust(ex8)
        bh = bh_adjust(ex8)
        self.assertEqual(sum(1 for x in bonf if x <= 0.05), 1)
        self.assertEqual(sum(1 for x in bh if x <= 0.05), 2)
        for p_b, p_h in zip(bonf, holm):
            self.assertLessEqual(p_h, p_b + 1e-12)

        # Verifikasi distribusi eksak jumlah digit 4D (Lampiran C.3 PDF)
        sp4 = exact_digit_sum_probs(4)
        self.assertEqual(len(sp4), 37)
        self.assertAlmostEqual(sum(sp4), 1.0, places=12)
        self.assertAlmostEqual(sp4[0], 1 / 10000, places=12)
        self.assertAlmostEqual(sp4[18], 670 / 10000, places=12)
        self.assertAlmostEqual(sp4[5], sp4[31], places=12)

        # Verifikasi Paradoks Ulang Tahun (Bab 2.7 PDF)
        self.assertGreaterEqual(birthday_repeat_prob(119, 10000), 0.50)
        self.assertLess(birthday_repeat_prob(118, 10000), 0.50)
        self.assertAlmostEqual(birthday_repeat_prob(100, 10000), 0.3914, places=3)

        # Verifikasi Runs & Ljung-Box aman pada deret konstan & contoh Bab 6.4(d)
        r_const = runs_test_binary([1, 1, 1, 1, 1])
        self.assertEqual(r_const[4], 1.0)
        lb_const = ljung_box_test([1.0, 1.0, 1.0, 1.0, 1.0], max_lag=3)
        self.assertEqual(lb_const[2], 1.0)
        runs_alt = runs_test_binary([0, 1] * 20)
        self.assertGreater(runs_alt[3], 2.0)

        # Verifikasi Daya Uji & Ukuran Sampel (Tabel 6.6 & Eq. 6.7 PDF)
        w13 = cohens_w([0.13] + [0.87 / 9] * 9, [0.1] * 10)
        self.assertAlmostEqual(w13, 0.10, places=3)
        self.assertAlmostEqual(chi2_power(w13, 500, df=9, alpha=0.05), 0.281, delta=0.01)
        self.assertAlmostEqual(sample_size_chi2_power(w13, df=9, target_power=0.80, alpha=0.05), 1565, delta=10)
        self.assertAlmostEqual(sample_size_two_sided_prop(0.10, 0.13, 0.05, 0.80), 843.0, delta=2.0)

        # Verifikasi Faktor Bayes Dirichlet-Multinomial (Bab 8.4 PDF: ~8.28e8)
        counts_t62 = [179, 201, 181, 191, 194, 213, 220, 209, 207, 205]
        _, bf01, _ = dirichlet_bayes_factor_01(counts_t62, alpha0=1.0)
        self.assertAlmostEqual(bf01 / 8.277e8, 1.0, places=2)

        # Verifikasi bias plug-in MI Miller-Madow (Bab 8.2 PDF: 0.1171 bit)
        self.assertAlmostEqual(mi_plugin_bias_bits(10, 10, 499), 0.1171, places=3)

        # Verifikasi Brier score seragam K=10 = 0.90 & EV Tabel 10.2 PDF
        self.assertAlmostEqual(brier_score_multiclass([0.1] * 10, 3), 0.90, places=10)
        ev2 = expected_value_metrics(0.01, 70.0, 0.01)
        self.assertAlmostEqual(ev2["ev_per_stake"], -0.29, places=4)
        self.assertAlmostEqual(ev2["breakeven_p"], 1.0 / 71.0, places=6)
        self.assertAlmostEqual(ev2["house_margin"], 0.29, places=4)

    def test_forecast_and_adaptive_bma_normalization(self) -> None:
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

        bma = fit_adaptive_bma(records, alpha_mix=0.05)
        self.assertEqual(len(bma.probs_4d), 10000)
        self.assertAlmostEqual(sum(bma.probs_4d), 1.0, places=10)
        self.assertAlmostEqual(sum(bma.expert_weights.values()), 1.0, places=2)
        self.assertIn("Uniform Random", bma.expert_weights)
        self.assertGreater(bma.expert_weights["Uniform Random"], 0.0)

    def test_randomness_edisi2_report(self) -> None:
        records = load_records(DEFAULT_DATA_PATH)
        rep = run_randomness_analysis(records, mc_runs=200, perm_runs=100, seed=42)
        self.assertFalse(rep.verdict_is_uniform)
        self.assertFalse(rep.verdict_is_deterministic)
        self.assertLess(rep.global_p, 1e-6)
        self.assertLess(rep.bigram_p, 1e-6)
        self.assertEqual(len(rep.digit_ci_stats), 10)
        self.assertEqual(len(rep.multiple_testing_table), 16)
        self.assertEqual(len(rep.runs_ljung_box_pos), 4)
        self.assertGreater(rep.bayes_factor["log10_bf10"], 2.0)  # type: ignore[operator]
        self.assertFalse(rep.modulo_bias_check["explained_by_8bit_modulo"])

    def test_full_backtest_suite_and_bma_beats_uniform(self) -> None:
        records = load_records(DEFAULT_DATA_PATH)
        full = run_full_backtest_suite(records, start_index=40, alpha_mix=0.05)
        self.assertEqual(len(full.models), 6)
        uniform_bits = full.models[0].avg_bits
        bma_model = full.models[-1]
        self.assertLess(bma_model.avg_bits, uniform_bits)
        self.assertGreater(bma_model.gain_bits_vs_uniform, 0.0)
        self.assertEqual(len(full.strategy_benchmarks_2d), 4)
        self.assertEqual(len(full.calibration_bins), 5)
        self.assertEqual(len(full.bma_alpha_sensitivity), 6)
        self.assertEqual(len(full.ev_examples), 3)
        # Kompatibilitas wrapper lama
        self.assertEqual(len(run_walk_forward_backtest(records, start_index=40)), 6)

    def test_add_record_and_ledger_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_file = Path(tmpdir) / "rekap angka.md"
            tmp_ledger = Path(tmpdir) / "ledger.jsonl"
            shutil.copy2(DEFAULT_DATA_PATH, tmp_file)

            before = load_records(tmp_file)
            expected_next = before[-1].periode + 1
            fc_bma = fit_adaptive_bma(before)
            locked = lock_prediction(
                fc_bma,
                data_path=tmp_file,
                ledger_path=tmp_ledger,
                model_mode="bma",
                expert_weights=fc_bma.expert_weights,
            )
            self.assertEqual(locked["status"], "PENDING")
            self.assertEqual(locked["target_periode"], expected_next)

            ev = evaluate_draw_with_forecast(before, fc_bma, "6120")
            self.assertEqual(ev.target_periode, expected_next)
            self.assertTrue(1 <= ev.rank_4d <= 10000)

            added = add_record("6120", path=tmp_file, tanggal="21 Dec 2026", hari="Senin")
            self.assertEqual(added.periode, expected_next)
            resolved_cnt = resolve_ledger_for_draw(ev, ledger_path=tmp_ledger)
            self.assertEqual(resolved_cnt, 1)

            summary = summarize_ledger(tmp_ledger)
            self.assertEqual(summary["resolved_count"], 1)
            self.assertEqual(summary["pending_count"], 0)
            self.assertEqual(summary["entries"][0]["actual_result"], "6120")

            # Duplikat periode manual harus ditolak tanpa merusak file
            after = load_records(tmp_file)
            with self.assertRaises(ValueError):
                add_record("9999", path=tmp_file, pasaran=f"GWIN - {expected_next}")
            self.assertEqual(len(load_records(tmp_file)), len(after))

    def test_web_dashboard_api_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_file = Path(tmpdir) / "rekap angka.md"
            tmp_ledger = Path(tmpdir) / "ledger.jsonl"
            shutil.copy2(DEFAULT_DATA_PATH, tmp_file)
            initial_records = load_records(tmp_file)
            initial_count = len(initial_records)

            server = create_server(data_path=tmp_file, host="127.0.0.1", port=0, ledger_path=tmp_ledger)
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
                        self.assertIn(needle, resp.read().decode("utf-8"))

                # 2. Overview API (default BMA mode)
                with opener.open(base + "/api/overview?mode=bma&alpha_mix=0.05", timeout=15) as resp:
                    ov = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(ov["meta"]["n_records"], initial_count)
                    self.assertEqual(ov["config"]["mode"], "bma")
                    self.assertIn("expert_weights", ov["forecast"])
                    self.assertIn("multiple_testing_table", ov["randomness"])
                    self.assertIn("bayes_factor", ov["randomness"])
                    self.assertIn("power_analysis", ov["randomness"])
                    self.assertIn("modulo_bias_check", ov["randomness"])
                    self.assertIn("data_quality", ov["randomness"])
                    self.assertTrue(ov["meta"]["next_jam"].endswith(":15"))
                    initial_last_hour = int(ov["meta"]["last_jam"].split(":")[0])

                # 3. Audit & EV API
                with opener.open(base + "/api/audit", timeout=10) as resp:
                    au = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(len(au["multiple_testing_table"]), 16)

                with opener.open(base + "/api/ev?format=4d&prob=0.0001&payout=3000", timeout=5) as resp:
                    ev_api = json.loads(resp.read().decode("utf-8"))
                    self.assertAlmostEqual(ev_api["ev_per_stake"], -0.6999, places=4)

                # 4. Ledger lock API
                req_lock = urllib.request.Request(
                    base + "/api/ledger/lock",
                    data=json.dumps({"mode": "bma", "alpha_mix": 0.05}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req_lock, timeout=10) as resp:
                    lk_res = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(lk_res["locked"]["status"], "PENDING")
                    self.assertEqual(lk_res["ledger"]["pending_count"], 1)

                # 5. Lookup & Eval API
                with opener.open(base + "/api/lookup?number=6102&mode=manual&decay=0.99", timeout=5) as resp:
                    lk = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(lk["result"], "6102")
                    self.assertTrue(1 <= lk["rank_4d"] <= 10000)

                req_eval = urllib.request.Request(
                    base + "/api/eval",
                    data=json.dumps({"result": "2121", "mode": "bma"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req_eval, timeout=10) as resp:
                    ev = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(ev["result"], "2121")
                self.assertEqual(len(load_records(tmp_file)), initial_count)

                # 6. Add API (persists & auto-resolves locked ledger entry!)
                req_add = urllib.request.Request(
                    base + "/api/add",
                    data=json.dumps({"result": "6102", "mode": "bma"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req_add, timeout=15) as resp:
                    added = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(added["saved"]["result"], "6102")
                    self.assertEqual(added["resolved_ledger_count"], 1)
                    self.assertEqual(added["overview"]["meta"]["n_records"], initial_count + 1)
                    self.assertEqual(added["overview"]["ledger_summary"]["resolved_count"], 1)

                # 7. Backtest API
                with opener.open(base + "/api/backtest?start=40&alpha_mix=0.05", timeout=20) as resp:
                    bt = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(len(bt["models"]), 6)
                    self.assertIn("bma_weight_history", bt)
                    self.assertIn("strategy_benchmarks_2d", bt)

                # 8. Validation & security error handling (HTTP 400 / 403)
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
                    (urllib.request.Request(base + "/api/overview?alpha_mix=inf"), 400),
                    (urllib.request.Request(base + "/api/ev?prob=2&payout=100"), 400),
                    (urllib.request.Request(base + "/static/../main.py"), 403),
                ):
                    with self.subTest(method=bad_req.get_method(), url=bad_req.full_url):
                        with self.assertRaises(urllib.error.HTTPError) as ctx:
                            opener.open(bad_req, timeout=5)
                        self.assertEqual(ctx.exception.code, expected_code)
                        ctx.exception.close()

                # 9. Schedule anchor tetap stabil walau tanggal input berganti hari (rollover)
                req_rollover = urllib.request.Request(
                    base + "/api/add",
                    data=json.dumps({"result": "2121", "tanggal": "19 Dec 2026", "hari": "Sabtu"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req_rollover, timeout=15) as resp:
                    ro = json.loads(resp.read().decode("utf-8"))
                    expected_hour = f"{(initial_last_hour + 2) % 24:02d}:15"
                    self.assertEqual(ro["overview"]["meta"]["last_jam"], expected_hour)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
