"""Formatter laporan terminal standar Audit Edisi 2.0 untuk keacakan, backtest, BMA, prediksi, dan ledger."""

from __future__ import annotations

from typing import Any

from .model import (
    BacktestSummary,
    DrawEvaluation,
    ForecastResult,
    FullBacktestReport,
    UNIFORM_BITS_4D,
)
from .randomness import POSITION_NAMES, RandomnessReport


def _bar(value: float, max_value: float, width: int = 24) -> str:
    if max_value <= 0:
        return ""
    filled = int(round((value / max_value) * width))
    filled = max(0, min(width, filled))
    return "#" * filled + "." * (width - filled)


def _sig_badge(p: float) -> str:
    if p < 1e-4:
        return "*** (EKSTREM)"
    if p < 0.005:
        return "*** (SANGAT KUAT)"
    if p < 0.05:
        return "*   (SIGNIFIKAN)"
    return "    (normal/acak)"


def format_randomness_report(rep: RandomnessReport, data_quality: dict[str, Any] | None = None) -> str:
    lines: list[str] = []
    sep = "=" * 86

    lines.append(sep)
    lines.append("  ANALISIS KEACAKAN & AUDIT STATISTIK STANDAR EDISI 2.0 — GWIN 4D")
    lines.append(sep)
    lines.append(
        f"Total Data    : {rep.n_records} periode "
        f"({rep.first_record.pasaran} [{rep.first_record.tanggal}] -> "
        f"{rep.last_record.pasaran} [{rep.last_record.tanggal}])"
    )
    lines.append(f"Result Akhir  : {rep.last_record.pasaran} = {rep.last_record.result} | Celah periode: {rep.period_gaps}")
    if data_quality:
        lines.append(
            f"Integritas    : SHA-256={str(data_quality['sha256'])[:16]}... | "
            f"Nol-depan terjaga={data_quality['leading_zero_preserved_count']} | "
            f"Baris rusak={len(data_quality['malformed_lines'])}"
        )
    lines.append(
        f"Statistik turunan sah: jumlah digit={rep.sum_digits_mean:.2f} "
        "(teori 18.00; digit mentah tetap diperlakukan sebagai label nominal)"
    )

    lines.append("\n[1] KESIMPULAN UTAMA (BERDASARKAN KOREKSI MULTIPLE TESTING & BAYES FACTOR)")
    lines.append("-" * 86)
    for idx, s in enumerate(rep.verdict_summary, start=1):
        lines.append(f"  {idx}. {s}")

    lines.append("\n[2] TABEL KOREKSI PENGUJIAN BERGANDA (BONFERRONI, HOLM, BENJAMINI–HOCHBERG q=5%)")
    lines.append("-" * 86)
    lines.append(
        f"  {'Uji':32s} | {'Statistik':18s} | {'p mentah':>9s} | {'Bonf':>8s} | {'BH':>8s} | Status"
    )
    lines.append("  " + "-" * 82)
    for e in rep.multiple_testing_table:
        st = "TOLAK H0" if e.rejected_bh else "normal"
        lines.append(
            f"  {e.name:32s} | {e.statistic:18s} | {e.p_raw:9.2e} | "
            f"{e.p_bonferroni:8.2e} | {e.p_bh:8.2e} | {st}"
        )
    if rep.multiplicity_ledger:
        ml_rej = [e for e in rep.multiplicity_ledger if bool(e["rejected_bh"])]
        canon_names = {e.name for e in rep.multiple_testing_table}
        extra_rej = [str(e["name"]) for e in ml_rej if str(e["name"]) not in canon_names]
        lines.append(
            f"  Ringkasan family lengkap (multiplicity_ledger): {len(ml_rej)}/{len(rep.multiplicity_ledger)} "
            "uji bertahan BH q=5%"
        )
        if extra_rej:
            lines.append("  Tambahan lolos BH di luar 16 kanonik: " + ", ".join(extra_rej[:8]))

    lines.append("\n[3] FREKUENSI DIGIT GLOBAL, WILSON 95% CI, & BAYES FACTOR")
    lines.append("-" * 86)
    total_digits = sum(rep.global_digit_counts)
    exp_d = total_digits / 10.0
    max_d = max(rep.global_digit_counts)
    bf = rep.bayes_factor
    pa = rep.power_analysis
    lines.append(
        f"  Chi-Square Global: chi2={rep.global_chi2:.2f}, df=9, p={rep.global_p:.2e} | "
        f"Cohen's w={pa['cohens_w_global']:.3f} | log10(BF10)={bf['log10_bf10']:+.3f} ({bf['interpretation']})"
    )
    for row in rep.digit_ci_stats:
        d = int(row["digit"])
        cnt = int(row["count"])
        pct = row["prop"] * 100.0
        lo = row["wilson_lo"] * 100.0
        hi = row["wilson_hi"] * 100.0
        dev = (cnt - exp_d) / exp_d * 100.0
        lines.append(
            f"  Digit {d}: {cnt:3d} ({pct:5.2f}%, {dev:+5.1f}%) CI95=[{lo:4.1f}–{hi:4.1f}%] |{_bar(cnt, max_d, 20)}|"
        )
    sens_s = ", ".join(f"α={x['alpha0']}: {x['log10_bf10']:+.2f}" for x in bf["sensitivity"])  # type: ignore[index]
    lines.append(f"  Sensitivitas Prior log10(BF10) : {sens_s}")

    lines.append("\n[4] ANALISIS DAYA UJI (MDE) & DIAGNOSTIK MODULO BIAS 8-BIT")
    lines.append("-" * 86)
    lines.append(
        f"  Efek min. terdeteksi (daya 80%, α=5%): per posisi w={pa['mde_w_per_pos_80pct']:.3f} | "
        f"global (4n) w={pa['mde_w_global_80pct']:.3f}"
    )
    for sc in pa["scenarios"]:  # type: ignore[index]
        lines.append(
            f"    - p1={sc['p1']:.2f} (w={sc['w']:.4f}): daya pos={sc['power_pos_at_n']*100:4.1f}%, "
            f"daya 4n={sc['power_global_at_4n']*100:4.1f}%, butuh n={sc['n_draws_needed_80pct_pos']} draw (pos)"
        )
    mb = rep.modulo_bias_check
    lines.append(
        f"  Modulo Bias 8-bit (0–5 vs 6–9): aktual={mb['pct_0_5']*100:.2f}% "
        f"(rasio {mb['ratio_per_digit_05_vs_69']:.3f}x) vs 8-bit mod 10={mb['expected_8bit_mod10_pct_0_5']*100:.2f}% "
        f"(rasio {mb['expected_8bit_ratio']:.2f}x) | GOF 10-bin χ²={mb['chi2_8bit_modulo']:.2f}, "
        f"p={mb['p_value_8bit_modulo']:.2e} -> "
        f"{'Konsisten dengan null full 10-bin modulo 8-bit (bukan bukti kausasi)' if mb['consistent_with_8bit_modulo'] else 'Tidak konsisten dengan null full 10-bin modulo 8-bit'}"
    )

    lines.append("\n[5] UJI EDISI 2.0: JUMLAH DIGIT, POLA MULTISET, GANJIL/GENAP, BESAR/KECIL")
    lines.append("-" * 86)
    ds = rep.digit_sum_test
    lines.append(f"  Jumlah Digit (chi2={ds['chi2']}, df={ds['df']}, p={ds['p_value']:.2e}): " + ", ".join(
        f"{b['label']}={b['observed']}/{b['expected']:.1f}" for b in ds["bins"]  # type: ignore[index]
    ))
    pm = rep.pattern_multiset_test
    lines.append(f"  Pola Multiset (chi2={pm['chi2']}, df={pm['df']}, p={pm['p_value']:.2e}): " + ", ".join(
        f"{c['label']}={c['observed']}/{c['expected']:.1f}" for c in pm["categories"]  # type: ignore[index]
    ))
    oe = rep.odd_even_test
    bs = rep.big_small_test
    lines.append(
        f"  Ganjil/Genap: chi2={oe['chi2']}, p={oe['p_value']:.4f} | "
        f"Besar/Kecil (≥5): chi2={bs['chi2']}, p={bs['p_value']:.4f}"
    )
    lines.append(
        f"  Duplikat Eksak 4D: {rep.duplicate_pairs} pasang (teori uniform {rep.expected_duplicate_pairs:.2f}, "
        f"peluang ≥1 ulang [ulang tahun] = {rep.birthday_prob_any_repeat*100:.1f}%)"
    )

    lines.append("\n[6] RUNS TEST, LJUNG–BOX Q, TRANSISI 10×10 MC, & MI DEBIASED (NOMINAL-INVARIAN)")
    lines.append("-" * 86)
    for row in rep.runs_ljung_box_pos:
        parts: list[str] = []
        for key, label in (("runs_big", "Runs(besar)"), ("runs_odd", "Runs(ganjil)"), ("lb_big", "LB(besar)"), ("lb_odd", "LB(ganjil)")):
            info = row[key]  # type: ignore[index]
            if not bool(info["estimable"]):  # type: ignore[index]
                parts.append(f"{label}=TIDAK DAPAT DIESTIMASI")
            elif key.startswith("runs"):
                parts.append(f"{label} z={info['z']:+.2f}(p={info['p_value']:.3f})")  # type: ignore[arg-type]
            else:
                parts.append(f"{label} Q={info['q']:4.1f}(p={info['p_value']:.3f})")  # type: ignore[arg-type]
        lines.append(f"  {str(row['position']):11s}: " + " | ".join(parts))
    lt = rep.lag1_transition_mc
    lines.append(
        f"  Transisi 10×10 Lag-1 ({lt['position']}): chi2={lt['chi2']}, df={lt['df']}, "
        f"p_MC={lt['p_monte_carlo']:.4f} (rata2 E/sel={lt['avg_expected_cell']})"
    )
    lines.append(
        f"  Scan Permutasi MI ({rep.mi_scan_total_tests} pasangan lag 1/2/3/4/24): "
        f"{len(rep.mi_scan_bh_sig)} bertahan koreksi BH q=5%"
    )
    mi_s = ", ".join(
        f"{x['pair']} raw={x['raw_bits']:.3f} bias={x['plugin_bias_bits']:.3f} deb={x['debiased_bits']:.3f}b"
        for x in rep.mi_lag1_debiased_bits
    )
    lines.append(f"  MI Lag-1 (bit, koreksi Miller–Madow): {mi_s}")
    lines.append(
        f"  Kandidat LCG mod 10000: {rep.lcg_candidates if rep.lcg_candidates else 'TIDAK ADA (bukan LCG sederhana)'}"
    )

    lines.append("\n[7] POLA STRUKTURAL & KONTROL MONTE CARLO")
    lines.append("-" * 86)
    for k, v in rep.monte_carlo_control.items():
        lines.append(
            f"  - {k:14s}: Obs={int(v['observed']):2d} vs Eksp-Empiris={v['emp_indep_mean']:5.2f} "
            f"(p={v['p_value']:.4f}) {_sig_badge(v['p_value']).strip()}"
        )

    lines.append("\n[8] KONSISTENSI BIAS PER HARI (STASIONERITAS)")
    lines.append("-" * 86)
    for tgl, hari, cnt, s012, s345, p01, abab in rep.draws_per_day:
        lines.append(
            f"  {tgl:12s} | {hari:6s} | n={cnt:2d} | {{0,1,2}}={s012:5.1%} | {{3,4,5}}={s345:5.1%} | "
            f"AS==KOP={p01:2d} | ABAB={abab}"
        )

    lines.append(sep)
    return "\n".join(lines)


def format_backtest_report(summaries: list[BacktestSummary], full: FullBacktestReport | None = None) -> str:
    lines: list[str] = []
    sep = "=" * 106
    lines.append(sep)
    lines.append(
        f"  WALK-FORWARD OUT-OF-SAMPLE BACKTEST ({summaries[0].n_evaluated} periode uji, zero leakage, proper scoring)"
    )
    lines.append(sep)
    lines.append(
        f"  {'Model':38s} | {'Bits':>7s} | {'Gain ±95%CI':>15s} | {'p-val':>6s} | "
        f"{'Brier':>6s} | {'PosT3':>5s} | {'2DT10':>5s} | {'4DT1000':>7s}"
    )
    lines.append("  " + "-" * 102)
    for s in summaries:
        g_str = f"{s.gain_bits_vs_uniform:+.3f} ±{s.gain_ci95_half:.3f}" if s.gain_ci95_half > 0 else f"{s.gain_bits_vs_uniform:+.3f}   (base)"
        lines.append(
            f"  {s.model_name:38s} | {s.avg_bits:7.4f} | {g_str:>15s} | {s.gain_p_value:6.4f} | "
            f"{s.brier_pos_avg:6.4f} | {s.pos_top3:4.1%} | {s.tail2d_top10:4.1%} | {s.top4d_1000:6.1%}"
        )
    if full is not None:
        lines.append("-" * 106)
        lines.append("  Benchmark Strategi Komunitas 2D Belakang (Top-10 dari 100, baseline acak = 10.0%):")
        for st in full.strategy_benchmarks_2d:
            lines.append(
                f"    - {str(st['strategy']):28s}: {st['hits']:2d}/{st['trials']} ({st['rate']*100:5.1f}%) "
                f"CI95=[{st['ci_lo']*100:4.1f}–{st['ci_hi']*100:4.1f}%] | z={st['z']:+.2f}, p={st['p_value']:.4f}"
            )
        lines.append("  Bobot Expert Adaptive BMA Saat Ini (otomatis adaptif saat regime bergeser):")
        lines.append("    " + " | ".join(f"{k}: {v*100:.1f}%" for k, v in full.bma_current_weights.items()))
        if full.bma_alpha_sensitivity:
            lines.append("  Sensitivitas Mixing Rate BMA (α):")
            lines.append(
                "    " + " | ".join(
                    f"α={row['alpha_mix']:.2f}: {row['avg_bits']:.4f}b ({row['gain_bits']:+.4f}, U={row['final_w_uniform']*100:.0f}%)"
                    for row in full.bma_alpha_sensitivity
                )
            )
        if full.calibration_bins:
            lines.append("  Kalibrasi Probabilitas Digit (Reliability BMA):")
            lines.append(
                "    " + " | ".join(
                    f"{b['label']}: pred={float(b['avg_predicted'])*100:.1f}% vs akt={float(b['actual_rate'])*100:.1f}% (n={b['n']})"
                    for b in full.calibration_bins if int(b["n"]) > 0
                )
            )
        lines.append("  Ilustrasi Nilai Harapan / EV Hipotetis (Tabel 10.2 Edisi 2.0):")
        for ev in full.ev_examples:
            lines.append(
                f"    - {str(ev['format']):20s}: payout={int(ev['net_payout_b'])}:1 | EV={ev['ev_per_stake']:+.4f}/stake | "
                f"margin={ev['house_margin']*100:.1f}% | p* impas={ev['breakeven_p']*100:.3f}% ({ev['edge_required_x']:.2f}x baseline)"
            )
    lines.append(sep)
    return "\n".join(lines)


def format_forecast_report(fc: ForecastResult, top_k: int = 15) -> str:
    lines: list[str] = []
    sep = "=" * 78
    lines.append(sep)
    lines.append(f"  PERHITUNGAN PROBABILITAS PERIODE BERIKUTNYA: GWIN - {fc.next_periode}")
    lines.append(sep)
    lines.append(f"  Model          : {fc.config.name}")
    lines.append(f"  Basis Data     : {fc.n_train} periode (hingga GWIN - {fc.last_periode}, N_efektif={fc.effective_n:.1f})")
    lines.append(
        f"  Entropi Model  : {fc.entropy_bits:.4f} bits (Random uniform = {UNIFORM_BITS_4D:.4f} bits, "
        f"ruang efektif = {fc.effective_space:.0f}/10.000)"
    )
    if fc.expert_weights:
        ew = " | ".join(f"{k}: {v*100:.1f}%" for k, v in fc.expert_weights.items())
        lines.append(f"  Bobot BMA Live : {ew}")
    lw = fc.learned_weights
    lines.append(
        f"  Bobot Struktur : P(AS==KOP)={lw['emp_p01']:.1%} (base {lw['base_p01']:.1%}) | "
        f"ekstra ABAB/AAAA={lw['w_abab']:.2%} | ekstra AABB={lw['w_aabb']:.2%}"
    )

    lines.append("\n[A] RANKING PROBABILITAS DIGIT PER POSISI (tertinggi -> terendah)")
    lines.append("-" * 78)
    ranked_pos = fc.ranked_digits_per_pos()
    for pos, name in enumerate(POSITION_NAMES):
        top5 = ranked_pos[pos][:5]
        bot5 = ranked_pos[pos][5:]
        top_s = "  ".join(f"{d}({p*100:4.1f}%)" for d, p, _ in top5)
        bot_s = "  ".join(f"{d}({p*100:4.1f}%)" for d, p, _ in bot5)
        lines.append(f"  {name:11s} | TOP-5: {top_s}")
        lines.append(f"  {'':11s} | BOT-5: {bot_s}")

    lines.append("\n[B] TOP 12 KOMBINASI 2D BELAKANG (KEPALA-EKOR) & 2D DEPAN (AS-KOP)")
    lines.append("-" * 78)
    top_tail = fc.top_2d("tail", 12)
    top_head = fc.top_2d("head", 12)
    lines.append("  2D Belakang (KEPALA-EKOR) [uniform=1.00%]:")
    lines.append("    " + "  ".join(f"{s}({p*100:.2f}%,{lf:.2f}x)" for s, p, lf in top_tail[:6]))
    lines.append("    " + "  ".join(f"{s}({p*100:.2f}%,{lf:.2f}x)" for s, p, lf in top_tail[6:12]))
    lines.append("  2D Depan (AS-KOP) [uniform=1.00%]:")
    lines.append("    " + "  ".join(f"{s}({p*100:.2f}%,{lf:.2f}x)" for s, p, lf in top_head[:6]))
    lines.append("    " + "  ".join(f"{s}({p*100:.2f}%,{lf:.2f}x)" for s, p, lf in top_head[6:12]))

    lines.append(f"\n[C] TOP {top_k} KOMBINASI 4D KESELURUHAN (probabilitas & lift vs 0.01%)")
    lines.append("-" * 78)
    lines.append(f"  {'Rank':>4s} | {'Angka':>5s} | {'Prob':>8s} | {'Lift':>7s} | Pola")
    lines.append("  " + "-" * 62)
    for idx, (num, pr, lf, tags) in enumerate(fc.top_4d(top_k), start=1):
        lines.append(f"  {idx:4d} | {num:>5s} | {pr*100:7.4f}% | {lf:6.2f}x | {', '.join(tags)}")

    lines.append("\n[D] TOP 10 KOMBINASI 4D POLA NORMAL (4 DIGIT BEDA / ABCD)")
    lines.append("-" * 78)
    top_abcd = fc.top_4d(10, predicate=lambda a, b, c, d: len({a, b, c, d}) == 4)
    for idx, (num, pr, lf, _) in enumerate(top_abcd, start=1):
        lines.append(f"  {idx:4d} | {num:>5s} | {pr*100:7.4f}% | {lf:6.2f}x")

    top1_prob = fc.top_4d(1)[0][1]
    lines.append("\n[CATATAN REALITAS PROBABILISTIK — EDISI 2.0]")
    lines.append(
        f"  Peringkat #1 memiliki lift ~{top1_prob/0.0001:.1f}x vs acak, tetapi peluang absolut tetap "
        f"{top1_prob*100:.3f}% (bukan kepastian). Untuk EV positif dengan pembayaran hipotetis 3.000:1 (4D), "
        "dibutuhkan lift ≥ 3.33x konsisten secara out-of-sample — bahan riset statistik, bukan jaminan hasil."
    )
    lines.append(sep)
    return "\n".join(lines)


def format_evaluation_report(ev: DrawEvaluation) -> str:
    lines: list[str] = []
    sep = "=" * 78
    lines.append(sep)
    lines.append(f"  EVALUASI ANGKA BARU: {ev.result} (Target GWIN - {ev.target_periode})")
    if ev.model_name:
        lines.append(f"  Model Pre-Draw: {ev.model_name}")
    lines.append(sep)
    status_bits = "MODEL MENANG atas Uniform" if ev.delta_bits_vs_uniform > 0 else "Uniform lebih unggul di draw ini"
    lines.append(
        f"  Skor 4D       : Rank #{ev.rank_4d:,}/10.000 (Top {ev.percentile_4d:.2f}%) | "
        f"Prob={ev.prob_4d*100:.4f}% ({ev.lift_4d:.2f}x vs acak)"
    )
    lines.append(
        f"  Surprise      : {ev.surprise_bits:.4f} bits vs Uniform {UNIFORM_BITS_4D:.4f} bits "
        f"-> Delta = {ev.delta_bits_vs_uniform:+.4f} bits ({status_bits})"
    )
    lines.append(
        f"  Brier Posisi  : {ev.brier_pos_avg:.4f} (baseline acak = 0.9000; lebih kecil = lebih baik)"
    )
    lines.append(
        f"  Pola & Relasi : [{', '.join(ev.pattern_tags)}] | "
        f"Jarak Hamming dari {ev.last_result} = {ev.hamming_to_last}/4 digit beda"
    )
    if ev.previous_exact_periods:
        lines.append(f"  Duplikat Eksak: YA! Pernah keluar di periode GWIN {ev.previous_exact_periods}")
    else:
        lines.append("  Duplikat Eksak: Belum pernah keluar sebelumnya di rekap.")

    lines.append("\n  Evaluasi Per Posisi:")
    hits_t1 = sum(1 for p in ev.pos_details if p["in_top1"])
    hits_t3 = sum(1 for p in ev.pos_details if p["in_top3"])
    hits_t5 = sum(1 for p in ev.pos_details if p["in_top5"])
    for p in ev.pos_details:
        pos_idx = int(p["pos"])  # type: ignore[arg-type]
        tag = "TOP-1!" if p["in_top1"] else ("TOP-3" if p["in_top3"] else ("TOP-5" if p["in_top5"] else "bawah"))
        lines.append(
            f"    {POSITION_NAMES[pos_idx]:11s}: digit={p['digit']} | rank=#{p['rank']:2d}/10 | "
            f"prob={float(p['prob'])*100:5.2f}% ({float(p['lift']):.2f}x) [{tag}]"
        )
    lines.append(f"  Ringkasan Posisi: Top-1={hits_t1}/4 | Top-3={hits_t3}/4 | Top-5={hits_t5}/4")
    lines.append(
        f"  Skor 2D       : Depan({ev.result[:2]}) rank #{ev.head_2d_rank}/100 ({ev.head_2d_prob*100:.2f}%) | "
        f"Belakang({ev.result[2:]}) rank #{ev.tail_2d_rank}/100 ({ev.tail_2d_prob*100:.2f}%)"
    )
    lines.append(sep)
    return "\n".join(lines)


def format_ledger_report(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    sep = "=" * 86
    lines.append(sep)
    lines.append("  PRE-DRAW PREDICTION LEDGER (AUDIT CAP WAKTU & SHA-256)")
    lines.append(sep)
    chain_ok = bool(summary.get("chain_valid", True))
    legacy_cnt = int(summary.get("legacy_unscorable_count", 0))
    lines.append(
        f"  Total Entri: {summary['total_entries']} | Pending: {summary['pending_count']} | "
        f"Resolved: {summary['resolved_count']} | Legacy-Unscorable: {legacy_cnt} | "
        f"Menang vs Uniform: {summary['wins_vs_uniform']}"
    )
    lines.append(f"  Rantai Hash: {'VALID' if chain_ok else 'ERROR'}" + (f" ({summary['ledger_error']})" if summary.get("ledger_error") else ""))
    if summary["resolved_count"] > 0:
        lines.append(
            f"  Kumulatif Gain: {summary['cumulative_gain_bits']:+.4f} bits "
            f"(rata2 {summary['avg_gain_bits']:+.4f} bits/draw)"
        )
    entries = summary["entries"]
    if not entries:
        lines.append("\n  Ledger masih kosong. Jalankan `python3 main.py predict --lock` atau tombol")
        lines.append("  'Kunci Prediksi di Ledger' pada UI sebelum angka baru keluar.")
    else:
        lines.append("\n  Waktu Lock                | Target     | Mode | Status   | Aktual | Delta Bits | Rank")
        lines.append("  " + "-" * 82)
        for e in entries[:25]:
            act = e.get("actual_result") or "----"
            db = f"{e['delta_bits_vs_uniform']:+.3f}" if e.get("delta_bits_vs_uniform") is not None else "   --"
            rk = f"#{e['actual_rank_4d']}" if e.get("actual_rank_4d") is not None else "  --"
            lines.append(
                f"  {str(e['created_at_local']):25s} | {str(e['target_pasaran']):10s} | "
                f"{str(e['model_mode']):4s} | {str(e['status']):8s} | {act:6s} | {db:>10s} | {rk:>6s}"
            )
    lines.append(sep)
    return "\n".join(lines)
