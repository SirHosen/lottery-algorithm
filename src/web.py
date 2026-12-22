"""Server web lokal (pure Python stdlib) & JSON REST API untuk Dashboard Audit Edisi 2.0 ALGORITMA ANGKA."""

from __future__ import annotations

import json
import math
import mimetypes
import threading
import urllib.parse
import webbrowser
from collections import Counter, OrderedDict, defaultdict
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .ledger import (
    DEFAULT_LEDGER_PATH,
    lock_prediction,
    resolve_ledger_for_draw,
    summarize_ledger,
    verify_ledger_chain_detail,
)
from .model import (
    UNIFORM_BITS_4D,
    ForecastResult,
    ModelConfig,
    evaluate_draw_with_forecast,
    fit_adaptive_bma,
    fit_forecast,
    run_full_backtest_suite,
)
from .parser import DEFAULT_DATA_PATH, DrawRecord, add_record, audit_data_quality, load_records, validate_result
from .randomness import POSITION_NAMES, run_randomness_analysis
from .stats_math import chi2_contingency, chi2_goodness_of_fit, classify_pattern, expected_value_metrics, normal_two_sided_p

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
MAX_JSON_BODY_BYTES = 65536
MAX_CACHE_ENTRIES = 32


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _anchor_hour_for_periode(records: list[DrawRecord]) -> int:
    """Tentukan residu (periode % 24) yang berkorespondensi dengan jam 00:15 secara stabil."""
    if not records:
        return 0
    by_day: dict[str, list[int]] = defaultdict(list)
    for r in records:
        by_day[r.tanggal].append(r.periode)

    full_day_starts = [min(ps) % 24 for ps in by_day.values() if len(ps) == 24]
    if full_day_starts:
        counts = Counter(full_day_starts)
        max_freq = max(counts.values())
        for mod_val in reversed(full_day_starts):
            if counts[mod_val] == max_freq:
                return mod_val

    latest_date = records[-1].tanggal
    return min(by_day[latest_date]) % 24


def _compute_shift_stats(records: list[DrawRecord], anchor_periode: int) -> dict[str, Any]:
    """Analisis distribusi digit & pola berdasarkan 4 shift jam (00:15..23:15)."""
    shift_defs = [
        ("Dini Hari", "00:15–05:15", range(0, 6)),
        ("Pagi", "06:15–11:15", range(6, 12)),
        ("Siang / Sore", "12:15–17:15", range(12, 18)),
        ("Malam", "18:15–23:15", range(18, 24)),
    ]
    shifts_out: list[dict[str, Any]] = []
    table: list[list[int]] = []
    for name, window, hrs in shift_defs:
        sub = [r for r in records if ((r.periode - anchor_periode) % 24) in hrs]
        ds = [d for r in sub for d in r.digits]
        c = Counter(ds)
        counts = [c[d] for d in range(10)]
        table.append(counts)
        chi2, _, pv = chi2_goodness_of_fit(counts) if ds else (0.0, 9, 1.0)
        tot = len(ds) or 1
        n_sub = len(sub) or 1
        shifts_out.append(
            {
                "name": name,
                "window": window,
                "n": len(sub),
                "counts": counts,
                "chi2": round(chi2, 2),
                "p_value": pv,
                "share_012": round(sum(c[d] for d in (0, 1, 2)) / tot, 4),
                "share_345": round(sum(c[d] for d in (3, 4, 5)) / tot, 4),
                "p01_rate": round(sum(1 for r in sub if r.digits[0] == r.digits[1]) / n_sub, 4),
                "abab_count": sum(1 for r in sub if r.digits[0] == r.digits[2] and r.digits[1] == r.digits[3]),
            }
        )
    hom_chi2, hom_df, hom_p = chi2_contingency(table)
    return {
        "shifts": shifts_out,
        "homogeneity_chi2": round(hom_chi2, 2),
        "homogeneity_df": hom_df,
        "homogeneity_p": hom_p,
    }


def _compute_regime_blocks(records: list[DrawRecord], block_size: int = 20) -> dict[str, Any]:
    """Hitung tren per blok periode (deteksi regime shift) & perbandingan 10 draw terakhir."""
    blocks: list[dict[str, Any]] = []
    for start in range(0, len(records), block_size):
        chunk = records[start : start + block_size]
        ds = [d for r in chunk for d in r.digits]
        c = Counter(ds)
        counts = [c[d] for d in range(10)]
        chi2, _, p_val = chi2_goodness_of_fit(counts)
        tot = len(ds)
        s012 = sum(c[d] for d in (0, 1, 2)) / tot if tot else 0.0
        s345 = sum(c[d] for d in (3, 4, 5)) / tot if tot else 0.0
        p01 = sum(1 for r in chunk if r.digits[0] == r.digits[1]) / len(chunk)
        abab = sum(1 for r in chunk if r.digits[0] == r.digits[2] and r.digits[1] == r.digits[3])
        blocks.append(
            {
                "label": f"P{chunk[0].periode}-{chunk[-1].periode}",
                "start_periode": chunk[0].periode,
                "end_periode": chunk[-1].periode,
                "n": len(chunk),
                "counts": counts,
                "chi2": round(chi2, 2),
                "p_value": p_val,
                "share_012": round(s012, 4),
                "share_345": round(s345, 4),
                "p01_rate": round(p01, 4),
                "abab_count": abab,
            }
        )

    recent = records[-10:] if len(records) >= 10 else records
    r_ds = [d for r in recent for d in r.digits]
    r_cnt = Counter(r_ds)
    all_ds = [d for r in records for d in r.digits]
    all_cnt = Counter(all_ds)
    recent_counts = [r_cnt[d] for d in range(10)]
    r_chi2, _, r_p = chi2_goodness_of_fit(recent_counts)

    recent_vs_all = []
    for d in range(10):
        rec_pct = (r_cnt[d] / len(r_ds)) if r_ds else 0.0
        all_pct = (all_cnt[d] / len(all_ds)) if all_ds else 0.0
        recent_vs_all.append(
            {
                "digit": d,
                "recent_count": r_cnt[d],
                "recent_pct": round(rec_pct, 4),
                "all_pct": round(all_pct, 4),
                "diff_pct": round(rec_pct - all_pct, 4),
            }
        )

    recent_012 = sum(r_cnt[d] for d in (0, 1, 2)) / len(r_ds) if r_ds else 0.3
    all_012 = sum(all_cnt[d] for d in (0, 1, 2)) / len(all_ds) if all_ds else 0.3

    # Uji pergeseran dua sampel: recent vs histori SEBELUMNYA (tanpa overlap).
    # Hindari p > 0.35 karena akan memicu alarm palsu ~65% waktu pada RNG seragam.
    prior = records[: len(records) - len(recent)]
    if len(prior) >= 10 and r_ds:
        p_ds = [d for r in prior for d in r.digits]
        p_cnt = Counter(p_ds)
        n_r = len(r_ds)
        n_p = len(p_ds)
        k_r = sum(r_cnt[d] for d in (0, 1, 2))
        k_p = sum(p_cnt[d] for d in (0, 1, 2))
        prior_012 = k_p / n_p
        pooled = (k_r + k_p) / (n_r + n_p)
        se = math.sqrt(pooled * (1.0 - pooled) * (1.0 / n_r + 1.0 / n_p)) if 0.0 < pooled < 1.0 else 0.0
        z_shift = (recent_012 - prior_012) / se if se > 0.0 else 0.0
        p_shift_012 = normal_two_sided_p(z_shift)
        drift_alert = p_shift_012 < 0.05
    else:
        prior_012 = all_012
        z_shift = 0.0
        p_shift_012 = 1.0
        drift_alert = False

    return {
        "blocks": blocks,
        "recent_window": len(recent),
        "recent_range": f"GWIN - {recent[0].periode} s/d GWIN - {recent[-1].periode}",
        "recent_chi2": round(r_chi2, 2),
        "recent_p": r_p,
        "recent_012": round(recent_012, 4),
        "all_012": round(all_012, 4),
        "prior_012": round(prior_012, 4),
        "shift_012_z": round(z_shift, 3),
        "shift_012_p": p_shift_012,
        "recent_vs_all": recent_vs_all,
        "drift_alert": drift_alert,
    }


def _parse_model_params(
    query: dict[str, list[str]],
    body: dict[str, Any] | None = None,
) -> tuple[str, float, ModelConfig]:
    def _get(key: str, default: str) -> str:
        if body is not None and key in body and body[key] is not None:
            return str(body[key])
        vals = query.get(key)
        return vals[0] if vals else default

    mode = _get("mode", "bma").lower().strip()
    if mode not in ("bma", "manual"):
        raise ValueError(f"Parameter mode harus 'bma' atau 'manual', diterima: {mode!r}")

    alpha_raw = float(_get("alpha_mix", "0.05"))
    if not math.isfinite(alpha_raw):
        raise ValueError("Parameter alpha_mix harus berupa angka berhingga (0.00 - 0.50).")
    alpha_mix = max(0.0, min(0.50, alpha_raw))

    decay_raw = float(_get("decay", "0.99"))
    if not math.isfinite(decay_raw):
        raise ValueError("Parameter decay harus berupa angka berhingga (0.80 - 1.00).")
    decay = max(0.80, min(1.0, decay_raw))

    m_pos_raw = _get("m_pos", "100").strip()
    if m_pos_raw.lower() in ("none", "pooled"):
        m_pos: float | None = None
    else:
        m_pos_val = float(m_pos_raw)
        if not math.isfinite(m_pos_val) or m_pos_val <= 0.0:
            raise ValueError("Parameter m_pos harus berupa angka positif berhingga atau 'pooled'.")
        m_pos = max(1.0, min(1000.0, m_pos_val))

    use_struct = _get("structural", "true").lower() not in ("false", "0", "no")
    label = f"Hier-Pos(M={m_pos if m_pos is not None else 'Pooled'}) + {'Struct' if use_struct else 'NoStruct'} + Decay({decay:.2f})"
    return mode, alpha_mix, ModelConfig(name=label, m_pos=m_pos, use_structural=use_struct, decay=decay)


class DashboardState:
    """Mengelola akses data & caching aman-thread untuk server dashboard."""

    def __init__(self, data_path: Path = DEFAULT_DATA_PATH, ledger_path: Path | None = None) -> None:
        self.data_path = data_path
        self.ledger_path = ledger_path or (
            DEFAULT_LEDGER_PATH if data_path.resolve() == DEFAULT_DATA_PATH.resolve()
            else data_path.parent / "prediction_ledger.jsonl"
        )
        self._lock = threading.RLock()
        self._randomness_cache: tuple[tuple[int, int, int, int], dict[str, Any]] | None = None
        self._backtest_cache: OrderedDict[tuple[int, int, int, int, int, float], dict[str, Any]] = OrderedDict()
        self._forecast_cache: OrderedDict[tuple[object, ...], ForecastResult] = OrderedDict()

    def _file_key(self, records: list[DrawRecord]) -> tuple[int, int, int, int]:
        if self.data_path.exists():
            st = self.data_path.stat()
            mtime_ns, size = st.st_mtime_ns, st.st_size
        else:
            mtime_ns, size = 0, 0
        last_p = records[-1].periode if records else 0
        return (len(records), last_p, mtime_ns, size)

    def get_records(self) -> list[DrawRecord]:
        with self._lock:
            return load_records(self.data_path)

    def _build_forecast(self, records: list[DrawRecord], mode: str, alpha_mix: float, cfg: ModelConfig) -> ForecastResult:
        key: tuple[object, ...] = (
            *self._file_key(records), mode, float(alpha_mix), cfg.name,
            cfg.alpha_global, cfg.m_pos, cfg.m_p01, cfg.use_structural, cfg.decay,
        )
        with self._lock:
            if key in self._forecast_cache:
                self._forecast_cache.move_to_end(key)
                return self._forecast_cache[key]
            fc = (
                fit_adaptive_bma(records, alpha_mix=alpha_mix)
                if mode == "bma" else fit_forecast(records, config=cfg)
            )
            self._forecast_cache[key] = fc
            while len(self._forecast_cache) > MAX_CACHE_ENTRIES:
                self._forecast_cache.popitem(last=False)
            return fc

    def get_randomness_payload(self, records: list[DrawRecord]) -> dict[str, Any]:
        with self._lock:
            key = self._file_key(records)
            if self._randomness_cache and self._randomness_cache[0] == key:
                return self._randomness_cache[1]

            dq = audit_data_quality(self.data_path)
            rep = run_randomness_analysis(records, mc_runs=400, perm_runs=300, seed=42)
            payload = {
                "data_quality": dq,
                "n_records": rep.n_records,
                "period_gaps": rep.period_gaps,
                "draws_per_day": [
                    {
                        "tanggal": tgl,
                        "hari": hari,
                        "n": cnt,
                        "share_012": round(s012, 4),
                        "share_345": round(s345, 4),
                        "p01": p01,
                        "abab": abab,
                    }
                    for tgl, hari, cnt, s012, s345, p01, abab in rep.draws_per_day
                ],
                "global_digit_counts": rep.global_digit_counts,
                "global_chi2": round(rep.global_chi2, 3),
                "global_p": rep.global_p,
                "digit_ci_stats": rep.digit_ci_stats,
                "pos_names": list(POSITION_NAMES),
                "pos_digit_counts": rep.pos_digit_counts,
                "pos_chi2_p": [{"chi2": round(c2, 2), "p_value": pv} for c2, pv in rep.pos_chi2_p],
                "homogeneity_chi2": round(rep.homogeneity_chi2, 2),
                "homogeneity_df": rep.homogeneity_df,
                "homogeneity_p": rep.homogeneity_p,
                "val_stats": {
                    "sum_digits_mean": round(rep.sum_digits_mean, 2),
                    "nominal_integer_tests_removed": True,
                },
                "exact_duplicates": [{"result": k, "periods": ps} for k, ps in rep.exact_duplicates],
                "duplicate_pairs": rep.duplicate_pairs,
                "expected_duplicate_pairs": round(rep.expected_duplicate_pairs, 2),
                "birthday_prob_any_repeat": round(rep.birthday_prob_any_repeat, 4),
                "hamming_le1_pairs": rep.hamming_le1_pairs,
                "expected_hamming_le1": round(rep.expected_hamming_le1, 1),
                "structural_patterns": [asdict(st) for st in rep.structural_patterns],
                "monte_carlo_control": rep.monte_carlo_control,
                "bigram_chi2": round(rep.bigram_chi2, 2),
                "bigram_p": rep.bigram_p,
                "top_bigrams": [{"pair": k, "count": v} for k, v in rep.top_bigrams],
                "bottom_bigrams": [{"pair": k, "count": v} for k, v in rep.bottom_bigrams],
                "two_d_stats": {
                    lbl: {
                        "unique": info["unique"],
                        "expected_unique": round(float(info["expected_unique"]), 1),
                        "chi2": round(float(info["chi2"]), 2),
                        "p_value": info["p_value"],
                        "top": [{"pair": k, "count": v} for k, v in info["top"]],  # type: ignore[union-attr]
                    }
                    for lbl, info in rep.two_d_stats.items()
                },
                "mi_permutation_sig": {
                    str(lag): [{"pair": name, "mi": round(mi, 4), "p_value": round(pv, 4)} for name, mi, pv in pairs]
                    for lag, pairs in rep.mi_permutation_sig.items()
                },
                "mi_scan_total_tests": rep.mi_scan_total_tests,
                "mi_scan_bh_sig": rep.mi_scan_bh_sig,
                "mi_lag1_debiased_bits": rep.mi_lag1_debiased_bits,
                "within_draw_mi": [
                    {"pair": name, "mi": round(mi, 4), "p_value": round(pv, 4)}
                    for name, mi, pv in rep.within_draw_mi
                ],
                "lcg_candidates": rep.lcg_candidates,
                "best_linear_digit_rules": [
                    {"rate": round(r, 4), "hits": h, "total": t, "rule": rule}
                    for r, h, t, rule in rep.best_linear_digit_rules
                ],
                # Edisi 2.0 additions
                "digit_sum_test": rep.digit_sum_test,
                "pattern_multiset_test": rep.pattern_multiset_test,
                "odd_even_test": rep.odd_even_test,
                "big_small_test": rep.big_small_test,
                "runs_ljung_box_pos": rep.runs_ljung_box_pos,
                "lag1_transition_mc": rep.lag1_transition_mc,
                "power_analysis": rep.power_analysis,
                "bayes_factor": rep.bayes_factor,
                "modulo_bias_check": rep.modulo_bias_check,
                "multiple_testing_table": [asdict(e) for e in rep.multiple_testing_table],
                "multiplicity_ledger": rep.multiplicity_ledger,
                "verdict_is_uniform": rep.verdict_is_uniform,
                "verdict_is_deterministic": rep.verdict_is_deterministic,
                "verdict_summary": rep.verdict_summary,
                "regime": _compute_regime_blocks(records, block_size=20),
                "shift_stats": _compute_shift_stats(records, _anchor_hour_for_periode(records)),
            }
            self._randomness_cache = (key, payload)
            return payload

    def _safe_ledger_summary(self) -> dict[str, Any]:
        try:
            return summarize_ledger(self.ledger_path)
        except (OSError, ValueError, TimeoutError) as exc:
            return {
                "total_entries": 0,
                "pending_count": 0,
                "resolved_count": 0,
                "legacy_unscorable_count": 0,
                "wins_vs_uniform": 0,
                "cumulative_gain_bits": 0.0,
                "avg_gain_bits": 0.0,
                "uniform_bits": round(UNIFORM_BITS_4D, 4),
                "chain_valid": False,
                "ledger_error": str(exc),
                "gain_scope": "per locked model prediction; not a per-unique-draw portfolio",
                "entries": [],
            }

    def get_overview(
        self,
        mode: str,
        alpha_mix: float,
        cfg: ModelConfig,
        top_k: int = 50,
    ) -> dict[str, Any]:
        records = self.get_records()
        fc = self._build_forecast(records, mode, alpha_mix, cfg)
        rand_payload = self.get_randomness_payload(records)

        anchor_p = _anchor_hour_for_periode(records)
        res_counts = Counter(r.result for r in records)
        history = []
        for idx, rec in enumerate(reversed(records), start=1):
            slot_h = (rec.periode - anchor_p) % 24
            history.append(
                {
                    "no": idx,
                    "tanggal": rec.tanggal,
                    "hari": rec.hari,
                    "jam": f"{slot_h:02d}:15",
                    "pasaran": rec.pasaran,
                    "periode": rec.periode,
                    "result": rec.result,
                    "tags": classify_pattern(rec.digits),
                    "is_duplicate": res_counts[rec.result] > 1,
                    "repeat_count": res_counts[rec.result],
                }
            )

        tail_matrix = [
            [round(fc.tail_2d_probs[a * 10 + b], 6) for b in range(10)]
            for a in range(10)
        ]

        def _pack_4d(items: list[tuple[str, float, float, list[str]]]) -> list[dict[str, Any]]:
            return [
                {
                    "rank": i,
                    "angka": num,
                    "prob": pr,
                    "lift": round(lf, 2),
                    "tags": tags,
                    "seen_before": res_counts[num] > 0,
                }
                for i, (num, pr, lf, tags) in enumerate(items, start=1)
            ]

        top_all = fc.top_4d(top_k)
        top_abcd = fc.top_4d(min(top_k, 40), predicate=lambda a, b, c, d: len({a, b, c, d}) == 4)
        top_special = fc.top_4d(
            min(top_k, 40),
            predicate=lambda a, b, c, d: (a == c and b == d) or (a == b and c == d) or (a == b),
        )

        top1_prob = top_all[0][1] if top_all else 0.0001
        last_slot_h = (records[-1].periode - anchor_p) % 24
        next_slot_h = (fc.next_periode - anchor_p) % 24

        return {
            "meta": {
                "n_records": len(records),
                "first_pasaran": records[0].pasaran,
                "first_tanggal": records[0].tanggal,
                "last_pasaran": records[-1].pasaran,
                "last_tanggal": records[-1].tanggal,
                "last_hari": records[-1].hari,
                "last_jam": f"{last_slot_h:02d}:15",
                "last_result": records[-1].result,
                "last_periode": records[-1].periode,
                "next_periode": fc.next_periode,
                "next_pasaran": f"GWIN - {fc.next_periode}",
                "next_jam": f"{next_slot_h:02d}:15",
                "schedule_label": "Tutup :00 · Undi :15 (tayang ±:20–:35)",
                "uniform_bits": round(UNIFORM_BITS_4D, 4),
            },
            "config": {
                "mode": mode,
                "alpha_mix": alpha_mix,
                "name": fc.config.name,
                "decay": cfg.decay,
                "m_pos": cfg.m_pos,
                "use_structural": cfg.use_structural,
            },
            "forecast": {
                "effective_n": round(fc.effective_n, 1),
                "entropy_bits": round(fc.entropy_bits, 4),
                "effective_space": round(fc.effective_space, 1),
                "gain_bits_vs_uniform": round(fc.gain_bits_vs_uniform, 4),
                "top1_prob": top1_prob,
                "top1_lift": round(top1_prob / 0.0001, 2),
                "expert_weights": fc.expert_weights,
                "learned_weights": fc.learned_weights,
                "global_probs": [round(p, 6) for p in fc.global_probs],
                "pos_probs": [[round(p, 6) for p in row] for row in fc.pos_probs],
                "pos_ranked": [
                    [{"digit": d, "prob": round(p, 6), "lift": round(lf, 3)} for d, p, lf in pos_list]
                    for pos_list in fc.ranked_digits_per_pos()
                ],
                "top_2d_tail": [
                    {"angka": s, "prob": round(p, 6), "lift": round(lf, 2)}
                    for s, p, lf in fc.top_2d("tail", 24)
                ],
                "top_2d_head": [
                    {"angka": s, "prob": round(p, 6), "lift": round(lf, 2)}
                    for s, p, lf in fc.top_2d("head", 24)
                ],
                "tail_2d_matrix": tail_matrix,
                "top_4d_all": _pack_4d(top_all),
                "top_4d_abcd": _pack_4d(top_abcd),
                "top_4d_special": _pack_4d(top_special),
            },
            "randomness": rand_payload,
            "ledger_summary": self._safe_ledger_summary(),
            "history": history,
        }

    def get_backtest(self, start_index: int = 40, alpha_mix: float = 0.05) -> dict[str, Any]:
        with self._lock:
            records = load_records(self.data_path)
            fkey = self._file_key(records)
            ckey = (fkey[0], fkey[1], fkey[2], fkey[3], start_index, round(alpha_mix, 3))
            if ckey in self._backtest_cache:
                self._backtest_cache.move_to_end(ckey)
                return self._backtest_cache[ckey]
            full = run_full_backtest_suite(records, start_index=start_index, alpha_mix=alpha_mix)
            payload = {
                "n_records": full.n_records,
                "start_index": full.start_index,
                "n_evaluated": full.n_evaluated,
                "alpha_mix": full.alpha_mix,
                "models": [asdict(s) for s in full.models],
                "bma_weight_history": full.bma_weight_history,
                "bma_current_weights": full.bma_current_weights,
                "bma_alpha_sensitivity": full.bma_alpha_sensitivity,
                "calibration_bins": full.calibration_bins,
                "strategy_benchmarks_2d": full.strategy_benchmarks_2d,
                "ev_examples": full.ev_examples,
            }
            self._backtest_cache[ckey] = payload
            while len(self._backtest_cache) > MAX_CACHE_ENTRIES:
                self._backtest_cache.popitem(last=False)
            return payload

    def eval_number(self, result: str, mode: str, alpha_mix: float, cfg: ModelConfig) -> dict[str, Any]:
        clean = validate_result(result)
        records = self.get_records()
        fc = self._build_forecast(records, mode, alpha_mix, cfg)
        ev = evaluate_draw_with_forecast(records, fc, clean)
        return asdict(ev)

    def lock_current_prediction(self, mode: str, alpha_mix: float, cfg: ModelConfig) -> dict[str, Any]:
        with self._lock:
            records = load_records(self.data_path)
            fc = self._build_forecast(records, mode, alpha_mix, cfg)
            entry = lock_prediction(
                fc,
                data_path=self.data_path,
                ledger_path=self.ledger_path,
                model_mode=mode,
                expert_weights=fc.expert_weights,
            )
            return {"locked": entry, "ledger": summarize_ledger(self.ledger_path)}

    def add_number(
        self,
        result: str,
        mode: str,
        alpha_mix: float,
        cfg: ModelConfig,
        tanggal: str | None = None,
        hari: str | None = None,
        pasaran: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            clean = validate_result(result)
            chain = verify_ledger_chain_detail(self.ledger_path)
            if chain["exists"] and not chain["valid"]:
                raise ValueError(
                    f"Penyimpanan dibatalkan agar dataset & ledger tidak split-brain; ledger korup: {chain['error']}"
                )
            records_before = load_records(self.data_path)
            fc_before = self._build_forecast(records_before, mode, alpha_mix, cfg)
            ev = evaluate_draw_with_forecast(records_before, fc_before, clean)
            new_rec = add_record(
                result=clean,
                path=self.data_path,
                tanggal=tanggal or None,
                hari=hari or None,
                pasaran=pasaran or None,
                expected_periode=fc_before.next_periode,
            )
            ledger_error: str | None = None
            try:
                resolved_count = resolve_ledger_for_draw(ev, ledger_path=self.ledger_path)
            except (OSError, ValueError, TimeoutError) as exc:
                resolved_count = 0
                ledger_error = str(exc)
            self._randomness_cache = None
            self._backtest_cache.clear()
            self._forecast_cache.clear()

        overview = self.get_overview(mode, alpha_mix, cfg)
        return {
            "saved": asdict(new_rec),
            "resolved_ledger_count": resolved_count,
            "ledger_error": ledger_error,
            "evaluation": asdict(ev),
            "overview": overview,
        }


def make_handler(state: DashboardState) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                "script-src 'self'; connect-src 'self'; frame-ancestors 'none'",
            )

        def _is_allowed_origin(self) -> bool:
            origin = self.headers.get("Origin")
            if not origin:
                return True
            parsed_origin = urllib.parse.urlparse(origin)
            return parsed_origin.scheme in ("http", "https") and (parsed_origin.hostname or "") in (
                "127.0.0.1",
                "localhost",
                "::1",
            )

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers()
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, file_path: Path) -> None:
            if not file_path.exists() or not file_path.is_file():
                self._send_json({"error": "File tidak ditemukan"}, status=HTTPStatus.NOT_FOUND)
                return
            mime, _ = mimetypes.guess_type(str(file_path))
            content_type = mime or "application/octet-stream"
            if content_type.startswith("text/") or content_type in ("application/javascript", "application/json"):
                content_type += "; charset=utf-8"
            data = file_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers()
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError("Header Content-Length tidak valid.") from exc
            if length < 0 or length > MAX_JSON_BODY_BYTES:
                raise ValueError(f"Ukuran body JSON tidak valid (maks {MAX_JSON_BODY_BYTES} byte).")
            if length == 0:
                return {}
            raw = self.rfile.read(length)
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("Body JSON harus berupa objek key-value ({...}).")
            return parsed

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)

            try:
                if path in ("/", "/index.html"):
                    self._send_file(WEB_DIR / "index.html")
                    return
                if path.startswith("/static/"):
                    rel = path.removeprefix("/static/")
                    web_root = WEB_DIR.resolve()
                    target = (web_root / rel).resolve()
                    if not target.is_relative_to(web_root):
                        self._send_json({"error": "Forbidden"}, status=HTTPStatus.FORBIDDEN)
                        return
                    self._send_file(target)
                    return
                if path == "/api/overview":
                    mode, alpha_mix, cfg = _parse_model_params(query)
                    top_k = max(10, min(200, int(query.get("top", ["50"])[0])))
                    self._send_json(state.get_overview(mode, alpha_mix, cfg, top_k=top_k))
                    return
                if path == "/api/backtest":
                    start = max(10, int(query.get("start", ["40"])[0]))
                    alpha_mix = float(query.get("alpha_mix", ["0.05"])[0])
                    if not math.isfinite(alpha_mix):
                        raise ValueError("Parameter alpha_mix harus berhingga.")
                    alpha_mix = max(0.0, min(0.50, alpha_mix))
                    self._send_json(state.get_backtest(start_index=start, alpha_mix=alpha_mix))
                    return
                if path == "/api/audit":
                    records = state.get_records()
                    self._send_json(state.get_randomness_payload(records))
                    return
                if path == "/api/ledger":
                    self._send_json(summarize_ledger(state.ledger_path))
                    return
                if path == "/api/lookup":
                    num = query.get("number", [""])[0]
                    mode, alpha_mix, cfg = _parse_model_params(query)
                    self._send_json(state.eval_number(num, mode, alpha_mix, cfg))
                    return
                if path == "/api/ev":
                    fmt = query.get("format", ["4d"])[0].lower().strip()
                    baselines = {"2d": 0.01, "3d": 0.001, "4d": 0.0001}
                    if fmt not in baselines:
                        raise ValueError(f"Parameter format harus '2d', '3d', atau '4d', diterima: {fmt!r}")
                    baseline = baselines[fmt]
                    prob = float(query.get("prob", [str(baseline)])[0])
                    payout = float(query.get("payout", ["3000"])[0])
                    if not (math.isfinite(prob) and math.isfinite(payout)) or prob < 0 or prob > 1 or payout < 0:
                        raise ValueError("Parameter prob (0..1) atau payout (>=0) tidak valid.")
                    self._send_json(expected_value_metrics(prob, payout, baseline))
                    return
                self._send_json({"error": f"Endpoint tidak dikenal: {path}"}, status=HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": f"Internal error: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self) -> None:
            if not self._is_allowed_origin():
                self._send_json({"error": "Origin tidak diizinkan (hanya loopback lokal)."}, status=HTTPStatus.FORBIDDEN)
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)

            try:
                body = self._read_json_body()
                mode, alpha_mix, cfg = _parse_model_params(query, body)
                if path == "/api/eval":
                    num = str(body.get("result", ""))
                    self._send_json(state.eval_number(num, mode, alpha_mix, cfg))
                    return
                if path == "/api/add":
                    num = str(body.get("result", ""))
                    payload = state.add_number(
                        result=num,
                        mode=mode,
                        alpha_mix=alpha_mix,
                        cfg=cfg,
                        tanggal=body.get("tanggal"),
                        hari=body.get("hari"),
                        pasaran=body.get("pasaran"),
                    )
                    self._send_json(payload)
                    return
                if path == "/api/ledger/lock":
                    self._send_json(state.lock_current_prediction(mode, alpha_mix, cfg))
                    return
                self._send_json({"error": f"Endpoint tidak dikenal: {path}"}, status=HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": f"Internal error: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    return DashboardHandler


def create_server(
    data_path: Path = DEFAULT_DATA_PATH,
    host: str = "127.0.0.1",
    port: int = 8765,
    ledger_path: Path | None = None,
) -> ReusableThreadingHTTPServer:
    state = DashboardState(data_path=data_path, ledger_path=ledger_path)
    handler = make_handler(state)
    return ReusableThreadingHTTPServer((host, port), handler)


def serve_dashboard(
    data_path: Path = DEFAULT_DATA_PATH,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> int:
    server = create_server(data_path=data_path, host=host, port=port)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print("=" * 72)
    print("  ALGORITMA ANGKA v2.0 — Audit-Grade Analytics Dashboard")
    print("=" * 72)
    print(f"  URL Dashboard : {url}")
    print(f"  File Data     : {data_path}")
    print("  Tekan Ctrl+C untuk menghentikan server.")
    print("=" * 72)

    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer dihentikan.")
    finally:
        server.server_close()
    return 0
