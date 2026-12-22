"""PDF-derived compliance and regression tests for Edisi 2.0.

Each behavioural case is anchored in the supplied research text. Oracle values
are independent examples from the document, not values copied from program
outputs. The document is Analisis_Matematis_Undian_Numerik_Edisi_2.0.txt.
"""
from __future__ import annotations

import math
import shutil
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import src.ledger as ledger
import src.model as model
import src.randomness as randomness
import src.stats_math as sm
from src.ledger import lock_prediction, resolve_ledger_for_draw
from src.model import ModelConfig, evaluate_draw_with_forecast, fit_adaptive_bma, fit_forecast
from src.parser import DrawRecord, add_record, load_records
from src.randomness import run_randomness_analysis
from src.web import DashboardState

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "rekap angka.md"


def records_for(results: list[str]) -> list[DrawRecord]:
    return [
        DrawRecord(no=i + 1, periode=i + 1, tanggal="", hari="", pasaran="TEST", result=value)
        for i, value in enumerate(results)
    ]


class DocumentWorkedExamples(unittest.TestCase):
    """Worked arithmetic supplied by the PDF, used as regression anchors."""

    def test_chi_square_table_6_2(self):
        counts = [179, 201, 181, 191, 194, 213, 220, 209, 207, 205]
        stat, df, p = sm.chi2_goodness_of_fit(counts)
        self.assertAlmostEqual(stat, 8.22, places=2)
        self.assertEqual(df, 9)
        self.assertAlmostEqual(p, 0.512, delta=0.001)

    def test_wilson_and_dirichlet_posterior_examples(self):
        lo, hi = sm.wilson_interval(220, 2000)
        self.assertAlmostEqual(lo, 0.0970, places=3)
        self.assertAlmostEqual(hi, 0.1245, places=3)
        blo, bhi = sm.beta_credible_interval(221, 1781)
        self.assertAlmostEqual(blo, 0.0970, places=3)
        self.assertAlmostEqual(bhi, 0.1245, places=3)

    def test_exact_4d_sum_table_c_3(self):
        probs = sm.exact_digit_sum_probs(4)
        expected_counts = [1, 4, 10, 20, 35, 56, 84, 120, 165, 220, 282, 348, 415, 480, 540, 592, 633, 660, 670]
        self.assertEqual([round(p * 10000) for p in probs[:19]], expected_counts)
        self.assertAlmostEqual(sum(probs[30:]), 0.021, places=14)
        self.assertAlmostEqual(probs[18], 670 / 10000, places=14)
        for s in range(37):
            self.assertAlmostEqual(probs[s], probs[36 - s], places=14)

    def test_power_table_6_6_and_exercise_9(self):
        for p1, sample, power500 in ((0.13, 1570, 0.281), (0.12, 3530, 0.136), (0.11, 14090, 0.068)):
            q = (1 - p1) / 9
            w = sm.cohens_w([p1] + [q] * 9, [0.1] * 10)
            self.assertLessEqual(abs(sm.sample_size_chi2_power(w) - sample), sample * 0.005)
            self.assertAlmostEqual(sm.chi2_power(w, 500, df=9), power500, delta=0.003)
        p1 = 0.12
        q = (1 - p1) / 9
        w = sm.cohens_w([p1] + [q] * 9, [0.1] * 10)
        self.assertAlmostEqual(sm.chi2_power(w, 300, df=9), 0.097, delta=0.002)

    def test_proportion_sample_sizes(self):
        for p1, expected, tolerance in ((0.105, 28628, 6), (0.11, 7248, 3), (0.12, 1855, 5), (0.13, 843, 2)):
            self.assertAlmostEqual(sm.sample_size_two_sided_prop(0.10, p1), expected, delta=tolerance)
        self.assertAlmostEqual(sm.sample_size_two_sided_prop(0.001, 0.002), 9910, delta=8)

    def test_bayes_factor_and_ev(self):
        _, bf01, _ = sm.dirichlet_bayes_factor_01([179, 201, 181, 191, 194, 213, 220, 209, 207, 205])
        self.assertAlmostEqual(bf01 / 8.277e8, 1.0, places=2)
        ev2 = sm.expected_value_metrics(0.01, 70, 0.01)
        ev3 = sm.expected_value_metrics(0.001, 500, 0.001)
        ev4 = sm.expected_value_metrics(0.0001, 3000, 0.0001)
        self.assertAlmostEqual(ev2["ev_per_stake"], -0.29)
        self.assertAlmostEqual(ev3["ev_per_stake"], -0.499)
        self.assertAlmostEqual(ev4["ev_per_stake"], -0.6999)
        self.assertAlmostEqual(ev2["breakeven_p"], 1 / 71)
        self.assertAlmostEqual(ev3["breakeven_p"], 1 / 501)
        self.assertAlmostEqual(ev4["breakeven_p"], 1 / 3001)


class StatisticalValidityRegressions(unittest.TestCase):
    def test_zero_expectation_with_observation_is_rejected(self):
        # Equation 6.1 divides by every Ei and assumes positive expected counts.
        with self.assertRaises(ValueError):
            sm.chi2_goodness_of_fit([0, 10], [1, 0])

    def test_zero_margins_do_not_inflate_contingency_df(self):
        _, df, p = sm.chi2_contingency([[0, 0], [0, 2]])
        self.assertEqual(df, 0)
        self.assertEqual(p, 1.0)

    def test_noncentral_power_df_one_large_lambda_is_not_truncated(self):
        # For df=1, X=(Z+sqrt(lambda))^2. At x=lambda the exact SF is
        # Phi(0)+Phi(-2 sqrt(lambda)), which is 0.5 to machine precision here.
        self.assertAlmostEqual(sm.noncentral_chi2_sf(1e12, 1, 1e12), 0.5, places=5)

    def test_prespecified_two_sided_binomial_p_value(self):
        func = getattr(sm, "binom_two_sided_p", None)
        self.assertTrue(callable(func), "Need a direction-independent exact binomial p-value for BH")
        self.assertAlmostEqual(func(8, 10, 0.5), 112 / 1024, places=12)

    def test_small_expected_cells_select_monte_carlo(self):
        # PDF Bab 6.2/6.5: Ei >= 5 or use exact/Monte Carlo with +1 correction.
        auto = getattr(sm, "chi2_gof_auto", None)
        self.assertTrue(callable(auto))
        small = auto([2, 3], [0.5, 0.5], mc_runs=100, seed=7)
        self.assertEqual(small["method"], "monte_carlo")
        self.assertGreaterEqual(small["p_value"], 1 / 101)
        large = auto([500, 0], [0.5, 0.5], mc_runs=100, seed=7)
        self.assertEqual(large["method"], "asymptotic")

    def test_integer_valuation_and_pearson_nominal_scan_are_removed(self):
        # PDF 1.2, 6.3, and error catalogue #18 forbid these as nominal-number tests.
        rep = run_randomness_analysis(records_for(["0000", "0001", "0002", "0003", "0007", "0008"]), mc_runs=10, perm_runs=10)
        self.assertFalse(hasattr(rep, "val_mean"))
        self.assertFalse(hasattr(rep, "val_mean_z"))
        self.assertFalse(hasattr(rep, "autocorr_lags"))

    def test_sparse_lcg_hits_are_not_a_deterministic_verdict(self):
        # a=1,c=1 has four hits here but 3->7 explicitly disproves global recurrence.
        rep = run_randomness_analysis(records_for(["0000", "0001", "0002", "0003", "0007", "0008"]), mc_runs=10, perm_runs=10)
        self.assertFalse(rep.verdict_is_deterministic)
        self.assertFalse(any("TIDAK ADA" not in s and "kandidat pola deterministik kuat" in s for s in rep.verdict_summary))

    def test_invalid_zero_monte_carlo_count_is_explicit(self):
        with self.assertRaises(ValueError):
            run_randomness_analysis(records_for(["0000", "0001", "0002", "0003", "0007", "0008"]), mc_runs=0, perm_runs=0)

    def test_top_k_uses_an_actual_total_ordering(self):
        # Bab 10.2: membership in exactly k predictions, not a fuzzy mid-rank.
        ranker = getattr(model, "rank_desc_tiebreak", None)
        self.assertTrue(callable(ranker))
        probs = [0.1] * 10
        self.assertEqual(ranker(probs, 0), 1)
        self.assertEqual(ranker(probs, 5), 6)
        self.assertEqual(ranker(probs, 9), 10)
    def test_modulo_ratio_alone_does_not_attribute_causation(self):
        # Bab 7.4: the full ten-bin null is [26]*6+[25]*4 per 256 raw digits.
        # These counts keep the same 26/25 group ratio but contradict that null.
        counts = [66, 6, 6, 6, 36, 36, 25, 25, 25, 25]
        flat = [d for d, count in enumerate(counts) for _ in range(count)]
        results = ["".join(str(d) for d in flat[i:i + 4]) for i in range(0, len(flat), 4)]
        rep = run_randomness_analysis(records_for(results), mc_runs=10, perm_runs=10)
        self.assertAlmostEqual(rep.modulo_bias_check["ratio_per_digit_05_vs_69"], 1.04)
        self.assertLess(rep.modulo_bias_check["p_value_8bit_modulo"], 0.001)
        self.assertFalse(rep.modulo_bias_check["explained_by_8bit_modulo"])

    def test_constant_binary_series_are_explicitly_not_estimable(self):
        # A constant sequence has no two-category Runs sampling variance. p=1
        # must not be presented as evidence of random behaviour.
        rep = run_randomness_analysis(records_for(["0000"] * 10), mc_runs=10, perm_runs=10)
        self.assertFalse(rep.runs_ljung_box_pos[0]["runs_big"]["estimable"])
        self.assertFalse(rep.runs_ljung_box_pos[0]["lb_big"]["estimable"])

    def test_invalid_eval_is_rejected_before_expensive_forecast(self):
        # Validation must precede model fitting; malformed input is not allowed
        # to consume an expensive BMA build before returning HTTP 400.
        with tempfile.TemporaryDirectory() as tmp:
            state = DashboardState(data_path=DATA, ledger_path=Path(tmp) / "ledger.jsonl")
            with patch("src.web.fit_adaptive_bma", side_effect=AssertionError("BMA must not run")) as builder:
                with self.assertRaises(ValueError):
                    state.eval_number("99", "bma", 0.05, ModelConfig())
                builder.assert_not_called()
    def test_noncentral_keeps_fractional_patnaik_df(self):
        lam = 20001.0
        expected_nu = (2.0 + 2.0 * lam) ** 3 / (2.0 + 3.0 * lam) ** 2
        with patch("src.stats_math.chi2_sf", return_value=0.5) as survival:
            sm.noncentral_chi2_sf(lam, 2, lam)
        self.assertAlmostEqual(float(survival.call_args.args[1]), expected_nu, places=9)

    def test_zero_effect_needs_infinite_sample(self):
        self.assertEqual(sm.sample_size_chi2_power(0.0), float("inf"))

    def test_alpha_mix_must_be_a_probability(self):
        records = load_records(DATA)[:60]
        with self.assertRaises(ValueError):
            model.fit_adaptive_bma(records, alpha_mix=2.0)
        with self.assertRaises(ValueError):
            model.fit_adaptive_bma(records, alpha_mix=float("nan"))
        with self.assertRaises(ValueError):
            model.run_full_backtest_suite(records, start_index=40, alpha_mix=-0.01)


class LedgerAndTargetIntegrityRegressions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.records = load_records(DATA)
        self.actual = "6120"
        self.target = f"GWIN - {self.records[-1].periode + 1}"

    def tearDown(self):
        self.tmp.cleanup()

    def test_add_rejects_mismatched_explicit_period(self):
        path = Path(self.tmp.name) / "data.md"
        shutil.copy2(DATA, path)
        wrong_period = self.records[-1].periode + 100
        with self.assertRaises(ValueError):
            add_record(
                self.actual,
                path=path,
                tanggal="20-12-2026",
                hari="Minggu",
                pasaran=f"GWIN - {wrong_period}",
                expected_periode=self.records[-1].periode + 1,
            )
        self.assertEqual(len(load_records(path)), len(self.records))

    def test_each_locked_model_is_resolved_with_its_own_pmf(self):
        path = Path(self.tmp.name) / "ledger.jsonl"
        bma = fit_adaptive_bma(self.records)
        manual = fit_forecast(self.records, ModelConfig("Manual audit", decay=0.80))
        lock_prediction(bma, ledger_path=path)
        lock_prediction(manual, ledger_path=path)
        expected_bma = evaluate_draw_with_forecast(self.records, bma, self.actual)
        expected_manual = evaluate_draw_with_forecast(self.records, manual, self.actual)
        self.assertNotAlmostEqual(expected_bma.surprise_bits, expected_manual.surprise_bits, places=4)
        count = resolve_ledger_for_draw(expected_bma, ledger_path=path)
        self.assertEqual(count, 2)
        summary = ledger.summarize_ledger(path)
        entries = {entry["model_name"]: entry for entry in summary["entries"]}
        self.assertAlmostEqual(entries[bma.config.name]["actual_surprise_bits"], expected_bma.surprise_bits, places=4)
        self.assertAlmostEqual(entries[manual.config.name]["actual_surprise_bits"], expected_manual.surprise_bits, places=4)

    def test_lock_resolution_is_append_only_hash_chained(self):
        path = Path(self.tmp.name) / "ledger.jsonl"
        forecast = fit_forecast(self.records, ModelConfig("Audit chain"))
        lock_prediction(forecast, ledger_path=path)
        original = path.read_bytes()
        ev = evaluate_draw_with_forecast(self.records, forecast, self.actual)
        resolve_ledger_for_draw(ev, ledger_path=path)
        after = path.read_bytes()
        self.assertTrue(after.startswith(original), "Resolution must append, never rewrite the lock")
        verifier = getattr(ledger, "verify_ledger_chain", None)
        self.assertTrue(callable(verifier))
        self.assertTrue(verifier(path))

    def test_duplicate_lock_for_same_model_and_dataset_is_rejected(self):
        path = Path(self.tmp.name) / "ledger.jsonl"
        forecast = fit_forecast(self.records, ModelConfig("Unique audit"))
        lock_prediction(forecast, ledger_path=path)
        with self.assertRaises(ValueError):
            lock_prediction(forecast, ledger_path=path)

    def test_corrupt_ledger_json_is_an_integrity_error(self):
        path = Path(self.tmp.name) / "ledger.jsonl"
        path.write_text("not-json\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            ledger.summarize_ledger(path)


if __name__ == "__main__":
    unittest.main()
