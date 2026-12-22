"""Contract tests for one integrated 2D/3D/4D research-prediction pipeline.

The target interface is tested here before implementation, in accordance with
TDD. Requirements and exact values come from the supplied Edisi 2.0 PDF.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import src.integrated as integrated
except ImportError:
    integrated = None


class IntegratedModulePresence(unittest.TestCase):
    def test_integrated_pipeline_exists(self):
        self.assertIsNotNone(integrated, "One shared research/prediction entry point is required")


@unittest.skipIf(integrated is None, "Integrated target is red until implemented")
class ProbabilityAndRNGContracts(unittest.TestCase):
    def test_probability_of_at_least_one_and_geometric_median(self):
        # Bab 2.2–2.3: 1-(1-p)^n and ceil(log(.5)/log(1-p)).
        self.assertAlmostEqual(integrated.at_least_once_probability(0.0001, 100), 0.00995066, places=7)
        self.assertEqual(integrated.geometric_median(0.01), 69)
        self.assertEqual(integrated.geometric_median(0.001), 693)
        self.assertEqual(integrated.geometric_median(0.0001), 6932)

    def test_monte_carlo_replication_target(self):
        # Bab 9.1: p(1-p)(1.96/epsilon)^2 = 182,476 for p=.05, eps=.001.
        self.assertEqual(integrated.monte_carlo_replications(0.05, 0.001), 182476)

    def test_byte_modulo_bias_and_rejection_sampling(self):
        # Bab 7.4: bytes 0..249 give exactly 25 outcomes of every digit;
        # bytes >=250 must be rejected rather than accepted through modulo 10.
        accepted = integrated.rejection_sample_digits(range(256), bits=8)
        self.assertEqual(len(accepted), 250)
        self.assertEqual([accepted.count(d) for d in range(10)], [25] * 10)
        with self.assertRaises(ValueError):
            integrated.rejection_sample_digits([256], bits=8)

    def test_exact_probability_sum_tail(self):
        # Exercise 11.6(6): 210 of 10,000 strings have 4D digit sum >=30.
        self.assertAlmostEqual(integrated.exact_sum_tail(4, 30), 0.021)


@unittest.skipIf(integrated is None, "Integrated target is red until implemented")
class DatasetAndPreregistrationContracts(unittest.TestCase):
    def make_record(self, result="0407", draw_id="D0001", rules="v1"):
        return integrated.ResearchRecord(
            draw_id=draw_id,
            draw_datetime="2026-01-01T20:00:00+07:00",
            result_string=result,
            source="synthetic test",
            format_k=len(result),
            rules_version=rules,
            mechanism="rng_perangkat_lunak",
            collected_at="2026-01-02T09:00:00+07:00",
            notes="test fixture",
        )

    def test_metadata_and_leading_zero_contract(self):
        # Lampiran B includes all these fields; 0407 remains text, not int 407.
        rec = self.make_record()
        self.assertEqual(rec.result_string, "0407")
        self.assertEqual(rec.digits, (0, 4, 0, 7))
        with self.assertRaises(ValueError):
            integrated.ResearchRecord(
                draw_id="bad", draw_datetime="", result_string="407", source="",
                format_k=4, rules_version="", mechanism="", collected_at="",
            )

    def test_duplicate_draw_id_is_rejected(self):
        records = [self.make_record(), self.make_record()]
        with self.assertRaises(ValueError):
            integrated.validate_research_records(records)

    def test_rules_versions_are_not_silently_mixed(self):
        # Bab 4.7/Lampiran B: changed mechanisms/rules need separate analysis.
        records = [self.make_record(rules="v1"), self.make_record(draw_id="D0002", rules="v2")]
        groups = integrated.group_by_rules_version(records)
        self.assertEqual(sorted(groups), ["v1", "v2"])
        with self.assertRaises(ValueError):
            integrated.predict_all_formats(records)

    def test_prespecified_ten_test_plan_is_hashed_before_analysis(self):
        # Bab 11.2 and Lampiran E: specified tests, alpha/q, directions and m.
        plan = integrated.AuditPlan.for_format(4, exploration_size=400)
        self.assertEqual(len(plan.test_names), 10)
        self.assertEqual(plan.alpha, 0.05)
        self.assertEqual(plan.fdr_q, 0.05)
        self.assertEqual(plan.direction, "two-sided")
        self.assertEqual(len(plan.plan_hash()), 64)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            plan.save(path)
            original = path.read_bytes()
            with self.assertRaises(FileExistsError):
                plan.save(path)
            self.assertEqual(path.read_bytes(), original)


@unittest.skipIf(integrated is None, "Integrated target is red until implemented")
class UnifiedForecastContracts(unittest.TestCase):
    def make_records(self, k, n=10, rules="v1"):
        records = []
        for t in range(n):
            result = "".join(str((t + pos) % 10) for pos in range(k))
            records.append(
                integrated.ResearchRecord(
                    draw_id=f"D{t:04d}",
                    draw_datetime=f"2026-01-{(t % 28) + 1:02d}T20:00:00+07:00",
                    result_string=result,
                    source="synthetic test",
                    format_k=k,
                    rules_version=rules,
                    mechanism="rng_perangkat_lunak",
                    collected_at=f"2026-01-{(t % 28) + 1:02d}T21:00:00+07:00",
                )
            )
        return records

    def test_one_program_supports_all_formats_and_coherent_marginals(self):
        for k in (2, 3, 4):
            with self.subTest(format=k):
                result = integrated.predict_all_formats(self.make_records(k))
                self.assertEqual(sorted(result), list(range(2, k + 1)))
                target = max(range(2, k + 1))
                forecast = result[target]
                self.assertEqual(len(forecast.probs), 10 ** k)
                self.assertAlmostEqual(sum(forecast.probs), 1.0)
                for pk, distribution in result.items():
                    self.assertEqual(len(distribution.probs), 10 ** pk)
                    self.assertAlmostEqual(sum(distribution.probs), 1.0)
                if k == 4:
                    # On this balanced history, posterior marginals are uniform.
                    self.assertAlmostEqual(forecast.probability("0123"), 0.0001)
                    self.assertAlmostEqual(result[2].probability("01"), 0.01)
                    self.assertAlmostEqual(result[3].probability("012"), 0.001)

    def test_top_k_is_exact_and_deterministic_under_ties(self):
        # Bab 10.2 requires a set of exactly k predictions; baseline is k/N.
        forecasts = integrated.predict_all_formats(self.make_records(4))
        fc = forecasts[4]
        self.assertEqual(fc.top_strings(2), ["0000", "0001"])
        self.assertTrue(fc.top_k_hit("0001", 2))
        self.assertFalse(fc.top_k_hit("0010", 2))
        self.assertEqual(fc.baseline_top_k(25), 25 / 10000)

    def test_prediction_scoring_and_derived_formats(self):
        forecasts = integrated.predict_all_formats(self.make_records(4))
        fc = forecasts[4]
        score = fc.score("0123")
        self.assertAlmostEqual(score.log_loss_bits, 4 * math.log2(10))
        self.assertAlmostEqual(score.brier_pos_avg, 0.9)
        self.assertAlmostEqual(score.delta_bits_vs_uniform, 0.0)
        self.assertEqual(sorted(forecasts), [2, 3, 4])

    def test_exploration_and_confirmation_are_real_temporal_splits(self):
        records = self.make_records(4, n=10)
        plan = integrated.AuditPlan.for_format(4, exploration_size=4, mc_runs=50)
        output = integrated.ResearchPipeline(records, plan=plan).run()
        metadata = output["report"]["sections"]["metadata"]
        self.assertEqual(metadata["n_exploration"], 4)
        self.assertEqual(metadata["n_confirmation"], 6)
        self.assertEqual(output["backtest"]["protocol"], "frozen_exploration_only")
        self.assertEqual(output["backtest"]["trials"], 6)

    def test_unsorted_direct_input_is_rejected(self):
        records = list(reversed(self.make_records(4, n=10)))
        with self.assertRaises(ValueError):
            integrated.validate_research_records(records)
        with self.assertRaises(ValueError):
            integrated.ResearchPipeline(records).run()

    def test_walk_forward_predictor_never_receives_the_current_draw(self):
        # Appendix D walk_forward_topk: predictor(draws[:t]), fixed top-k set.
        draws = list(range(20))
        histories = []

        def predictor(history):
            histories.append(list(history))
            return [7, 8, 9]

        result = integrated.walk_forward_topk(draws, predictor, k_top=3, start=7, n_space=100)
        self.assertEqual(result["trials"], 13)
        self.assertEqual(result["hits"], 3)
        self.assertEqual(result["baseline"], 0.03)
        self.assertEqual(histories, [draws[:t] for t in range(7, 20)])
        self.assertIn("ci95", result)
        self.assertIn("p_two_sided", result)

    def test_unified_report_contains_required_research_sections(self):
        # Lampiran E: preregistration through reproducibility and limitations.
        output = integrated.ResearchPipeline(self.make_records(4)).run()
        sections = output["report"]["sections"]
        for name in ("objective", "metadata", "hypotheses", "multiple_testing", "power", "walk_forward", "limitations", "reproducibility"):
            self.assertIn(name, sections)
        self.assertEqual(output["forecast"][4].n_space, 10000)
        self.assertIn("no_guaranteed_prediction", output["report"]["warnings"])


@unittest.skipIf(integrated is None, "Integrated target is red until implemented")
class IntegratedCLIContract(unittest.TestCase):
    def test_main_entrypoint_accepts_research_csv(self):
        result = """draw_id,draw_datetime,source,format,result_string,rules_version,mechanism,collected_at,notes
D1,2026-01-01T20:00:00+07:00,synthetic,2D,01,v1,rng_perangkat_lunak,2026-01-01T21:00:00+07:00,
D2,2026-01-02T20:00:00+07:00,synthetic,2D,12,v1,rng_perangkat_lunak,2026-01-02T21:00:00+07:00,
D3,2026-01-03T20:00:00+07:00,synthetic,2D,23,v1,rng_perangkat_lunak,2026-01-03T21:00:00+07:00,
"""
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "research.csv"
            output = Path(tmp) / "forecast.json"
            source.write_text(result, encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, "main.py", "predict", "--research-data", str(source), "--top", "2", "--json-out", str(output)],
                check=False, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(payload["forecasts"]["2"]["n_space"], 100)
            self.assertEqual(len(payload["forecasts"]["2"]["top"]), 2)


if __name__ == "__main__":
    unittest.main()
