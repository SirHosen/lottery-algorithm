"""Formatter laporan terminal yang rapi untuk analisis keacakan, backtest, prediksi, dan evaluasi live."""

from __future__ import annotations

from .model import BacktestSummary, DrawEvaluation, ForecastResult, UNIFORM_BITS_4D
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


def format_randomness_report(rep: RandomnessReport) -> str:
    lines: list[str] = []
    sep = "=" * 78

    lines.append(sep)
    lines.append("  ANALISIS KEACAKAN & DETEKSI POLA DATA 4-DIGIT (GWIN)")
    lines.append(sep)
    lines.append(
        f"Total Data    : {rep.n_records} periode "
        f"({rep.first_record.pasaran} [{rep.first_record.tanggal}] -> "
        f"{rep.last_record.pasaran} [{rep.last_record.tanggal}])"
    )
    lines.append(f"Result Akhir  : {rep.last_record.pasaran} = {rep.last_record.result} | Celah periode: {rep.period_gaps}")
    lines.append(
        f"Statistik 4D  : min={rep.val_min:04d}, max={rep.val_max:04d}, "
        f"rata2={rep.val_mean:.1f} (teori 4999.5, z={rep.val_mean_z:+.2f}), "
        f"rata2 jumlah 4 digit={rep.sum_digits_mean:.2f} (teori 18.00)"
    )

    lines.append("\n[1] KESIMPULAN UTAMA (RANDOM ATAU BERPOLA?)")
    lines.append("-" * 78)
    for idx, s in enumerate(rep.verdict_summary, start=1):
        lines.append(f"  {idx}. {s}")

    lines.append("\n[2] DISTRIBUSI FREKUENSI DIGIT GLOBAL (680+ digit)")
    lines.append("-" * 78)
    total_digits = sum(rep.global_digit_counts)
    exp_d = total_digits / 10.0
    max_d = max(rep.global_digit_counts)
    lines.append(
        f"  Uji Chi-Square Global: chi2 = {rep.global_chi2:.2f}, df = 9, "
        f"p = {rep.global_p:.2e}  {_sig_badge(rep.global_p)}"
    )
    for d in range(10):
        cnt = rep.global_digit_counts[d]
        pct = cnt / total_digits * 100.0
        dev = (cnt - exp_d) / exp_d * 100.0
        lines.append(
            f"  Digit {d} : {cnt:3d} ({pct:5.2f}%, {dev:+5.1f}% vs 10%)  |{_bar(cnt, max_d, 26)}|"
        )

    lines.append("\n[3] DISTRIBUSI PER POSISI (AS / KOP / KEPALA / EKOR)")
    lines.append("-" * 78)
    lines.append("  Posisi       |   0   1   2   3   4   5   6   7   8   9 |   chi2   p-value")
    lines.append("  -------------+-----------------------------------------+-------------------")
    for pos, name in enumerate(POSITION_NAMES):
        row_str = " ".join(f"{c:3d}" for c in rep.pos_digit_counts[pos])
        c2, pv = rep.pos_chi2_p[pos]
        lines.append(f"  {name:12s} | {row_str} | {c2:6.2f}  {pv:.5f}")
    lines.append(
        f"  Uji Homogenitas 4 Posisi (4x10): chi2={rep.homogeneity_chi2:.2f}, "
        f"df={rep.homogeneity_df}, p={rep.homogeneity_p:.4f} "
        "(p>0.05 => ke-4 posisi berbagi bias digit global yg mirip)"
    )

    lines.append("\n[4] POLA STRUKTURAL 4-DIGIT (BINOMIAL EKSAK + KONTROL MONTE CARLO)")
    lines.append("-" * 78)
    lines.append(f"  {'Pola':38s} | {'Obs':>3s} | {'Eksp':>5s} | {'Rasio':>6s} | {'p-value':>9s} | Status")
    lines.append("  " + "-" * 74)
    for st in rep.structural_patterns:
        lines.append(
            f"  {st.name:38s} | {st.observed:3d} | {st.expected:5.2f} | "
            f"{st.ratio:5.2f}x | {st.p_value:9.2e} | {st.direction} {_sig_badge(st.p_value).strip()}"
        )
    lines.append("\n  Kontrol Monte Carlo (menguji pola SETELAH memperhitungkan bias digit per posisi):")
    for k, v in rep.monte_carlo_control.items():
        lines.append(
            f"    - {k:14s}: Obs={int(v['observed']):2d} vs Eksp-Empiris={v['emp_indep_mean']:5.2f} "
            f"(p={v['p_value']:.4f}) {_sig_badge(v['p_value']).strip()}"
        )
    if rep.exact_duplicates:
        dup_str = ", ".join(f"{num}({len(ps)}x: P{ps})" for num, ps in rep.exact_duplicates)
        lines.append(
            f"  Duplikat Eksak 4D: {rep.duplicate_pairs} pasang (teori uniform {rep.expected_duplicate_pairs:.2f}) -> {dup_str}"
        )
    lines.append(
        f"  Pasangan Hamming<=1 (>=3 digit posisi sama): {rep.hamming_le1_pairs} "
        f"(teori uniform {rep.expected_hamming_le1:.1f})"
    )

    lines.append("\n[5] ANALISIS BIGRAM & 2D (HEAD / MID / TAIL)")
    lines.append("-" * 78)
    lines.append(
        f"  Bigram bersebelahan (100 bin): chi2={rep.bigram_chi2:.2f}, df=99, "
        f"p={rep.bigram_p:.2e} {_sig_badge(rep.bigram_p)}"
    )
    lines.append("  Top 12 Bigram   : " + ", ".join(f"{k}:{v}" for k, v in rep.top_bigrams))
    lines.append("  Bottom 10 Bigram: " + ", ".join(f"{k}:{v}" for k, v in rep.bottom_bigrams))
    for lbl, info in rep.two_d_stats.items():
        top_s = ", ".join(f"{k}({v})" for k, v in info["top"][:6])  # type: ignore[index]
        lines.append(
            f"  {lbl:22s}: unik={info['unique']}/100 (eksp {info['expected_unique']:.1f}), "
            f"chi2={info['chi2']:.1f}, p={info['p_value']:.5f} | Top: {top_s}"
        )

    lines.append("\n[6] UJI KETERGANTUNGAN WAKTU, MARKOV, & RUMUS DETERMINISTIK")
    lines.append("-" * 78)
    if rep.significant_autocorr_lags:
        ac_s = ", ".join(f"lag-{l}: r={r:+.3f}" for l, r in rep.significant_autocorr_lags)
    else:
        ac_s = "Tidak ada (semua dalam batas noise acak)"
    lines.append(f"  Autokorelasi 4D signifikan (lag 1-24): {ac_s}")
    for lag, pairs in rep.mi_permutation_sig.items():
        if pairs:
            ps = ", ".join(f"{name}(MI={mi:.3f}, p={pv:.3f})" for name, mi, pv in pairs)
        else:
            ps = "Tidak ada pasangan signifikan (p<0.05)"
        lines.append(f"  Uji Permutasi MI Lag-{lag:<2d} (16 pasang) : {ps}")
    within_s = ", ".join(f"{name}(p={pv:.3f})" for name, _, pv in rep.within_draw_mi)
    lines.append(f"  MI antar posisi dalam 1 draw         : {within_s}")
    lines.append(
        f"  Kandidat LCG (a*X+c) mod 10000       : "
        f"{rep.lcg_candidates if rep.lcg_candidates else 'TIDAK ADA (bukan LCG sederhana)'}"
    )
    if rep.best_linear_digit_rules:
        top_r = rep.best_linear_digit_rules[0]
        lines.append(
            f"  Aturan linier modular terbaik        : {top_r[3]} -> {top_r[0]:.1%} ({top_r[1]}/{top_r[2]}) "
            "(tidak melebihi bias digit statis)"
        )
    else:
        lines.append("  Aturan linier modular terbaik        : Tidak ada yang melampaui ambang 19%")

    lines.append("\n[7] KONSISTENSI BIAS PER HARI (STASIONERITAS)")
    lines.append("-" * 78)
    lines.append("  Tanggal      | Hari   |  N | Share {0,1,2} (eksp 30%) | Share {3,4,5} | AS==KOP | ABAB")
    lines.append("  -------------+--------+----+--------------------------+---------------+---------+-----")
    for tgl, hari, cnt, s012, s345, p01, abab in rep.draws_per_day:
        lines.append(
            f"  {tgl:12s} | {hari:6s} | {cnt:2d} | {s012:6.1%}                   | {s345:6.1%}        | {p01:7d} | {abab:4d}"
        )

    lines.append(sep)
    return "\n".join(lines)


def format_backtest_report(summaries: list[BacktestSummary]) -> str:
    lines: list[str] = []
    sep = "=" * 96
    lines.append(sep)
    lines.append(f"  WALK-FORWARD OUT-OF-SAMPLE BACKTEST ({summaries[0].n_evaluated} periode uji, tanpa kebocoran data)")
    lines.append(sep)
    lines.append(
        f"  {'Model':38s} | {'Bits':>7s} | {'Gain':>7s} | {'EffSpace':>8s} | "
        f"{'Pos T3':>6s} | {'2D T10':>6s} | {'4D T500':>7s} | {'4D T1000':>8s}"
    )
    lines.append("  " + "-" * 92)
    for s in summaries:
        lines.append(
            f"  {s.model_name:38s} | {s.avg_bits:7.4f} | {s.gain_bits_vs_uniform:+7.4f} | "
            f"{s.effective_space:8.1f} | {s.pos_top3:5.1%} | {s.tail2d_top10:5.1%} | "
            f"{s.top4d_500:6.1%} | {s.top4d_1000:7.1%}"
        )
    lines.append("-" * 96)
    lines.append("  Catatan Metrik (semua dievaluasi pada angka yang BELUM pernah dilihat model):")
    lines.append("  - Bits      : Cross-entropy rata-rata/periode (lebih KECIL = lebih baik; acak murni = 13.2877 bits).")
    lines.append("  - EffSpace  : Ukuran ruang tebak efektif = 2^Bits (acak = 10,000).")
    lines.append("  - Pos T3    : Akurasi Top-3 digit per posisi (acak = 30.0%).")
    lines.append("  - 2D T10    : Akurasi Top-10 angka 2D Belakang (acak = 10.0%).")
    lines.append("  - 4D T500   : Persentase result jatuh di Top-500 dari 10.000 angka (acak = 5.0%).")
    lines.append("  - 4D T1000  : Persentase result jatuh di Top-1000 dari 10.000 angka (acak = 10.0%).")
    lines.append(sep)
    return "\n".join(lines)


def format_forecast_report(fc: ForecastResult, top_k: int = 15) -> str:
    lines: list[str] = []
    sep = "=" * 78
    lines.append(sep)
    lines.append(f"  PERHITUNGAN PROBABILITAS PERIODE BERIKUTNYA: GWIN - {fc.next_periode}")
    lines.append(sep)
    lines.append(f"  Model          : {fc.config.name} (decay={fc.config.decay}, M_pos={fc.config.m_pos})")
    lines.append(f"  Basis Data     : {fc.n_train} periode (hingga GWIN - {fc.last_periode}, N_efektif={fc.effective_n:.1f})")
    lines.append(
        f"  Entropi Model  : {fc.entropy_bits:.4f} bits (Random uniform = {UNIFORM_BITS_4D:.4f} bits, "
        f"ruang efektif = {fc.effective_space:.0f}/10.000)"
    )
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
    lines.append("\n[CATATAN REALITAS PROBABILISTIK]")
    lines.append(
        f"  Meski angka teratas punya peluang ~{top1_prob/0.0001:.1f}x lebih tinggi dari acak, "
        f"probabilitas absolut 1 angka tetap {top1_prob*100:.3f}% (bukan kepastian). "
        "Gunakan hasil ini untuk analisis statistik & pengujian hipotesis pada periode baru."
    )
    lines.append(sep)
    return "\n".join(lines)


def format_evaluation_report(ev: DrawEvaluation) -> str:
    lines: list[str] = []
    sep = "=" * 78
    lines.append(sep)
    lines.append(f"  EVALUASI ANGKA BARU: {ev.result} (Target GWIN - {ev.target_periode})")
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
