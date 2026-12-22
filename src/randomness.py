"""Suite uji keacakan (randomness diagnostics) standar Audit Edisi 2.0 & deteksi pola data 4-digit.

Menambahkan uji-uji resmi dari *Analisis Matematis Hasil Undian Numerik Edisi 2.0*:
- Distribusi eksak jumlah digit (6 kelas, Bab 3.7 & Lampiran C)
- Sebaran pola multiset 4D (50.4% / 43.2% / 2.7% / 3.7%, Tabel 3.3)
- Distribusi ganjil–genap & besar–kecil per draw (Binomial(4, 0.5), Bab 3.8)
- Wald–Wolfowitz Runs test & Ljung–Box Q atas indikator biner nominal-invarian (Bab 6.4(d)-(e))
- Uji independensi transisi 10x10 lag-1 dengan p-value Monte Carlo (Bab 6.4(c) & 6.5)
- Wilson 95% CI, z-score, dan interval kredibel Bayesian Beta per digit (Bab 6.3 & 8.4)
- Cohen's w, daya uji Chi-Square non-sentral, dan efek minimum terdeteksi / MDE (Bab 6.6)
- Faktor Bayes Dirichlet–Multinomial (BF01 / BF10) + sensitivitas prior (Bab 8.4)
- Koreksi pengujian berganda Bonferroni, Holm, dan Benjamini–Hochberg / FDR (Bab 6.8)
- Bias-corrected Mutual Information (Miller–Madow) dalam satuan bit (Bab 8.2)
- Diagnostik Modulo Bias 8-bit & peluang eksak Paradoks Ulang Tahun (Bab 2.7 & 7.4)
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass

from .parser import DrawRecord
from .stats_math import (
    Z_95,
    beta_credible_interval,
    bh_adjust,
    binom_two_sided_p,
    birthday_repeat_prob,
    bonferroni_adjust,
    chi2_contingency,
    chi2_goodness_of_fit,
    chi2_gof_auto,
    chi2_power,
    cohens_w,
    dirichlet_bayes_factor_01,
    exact_digit_sum_probs,
    holm_adjust,
    ljung_box_test,
    mi_plugin_bias_bits,
    minimum_detectable_w,
    mutual_info_bits,
    normal_two_sided_p,
    runs_test_binary,
    sample_size_chi2_power,
    sample_size_two_sided_prop,
    wilson_interval,
)

POSITION_NAMES = ("AS (P1)", "KOP (P2)", "KEPALA (P3)", "EKOR (P4)")


@dataclass
class PatternStat:
    name: str
    observed: int
    expected: float
    ratio: float
    p_value: float
    direction: str  # "OVER" | "UNDER"
    examples: list[str]


@dataclass
class MultipleTestEntry:
    name: str
    category: str
    statistic: str
    p_raw: float
    p_bonferroni: float
    p_holm: float
    p_bh: float
    rejected_bh: bool
    rejected_bonf: bool


@dataclass
class RandomnessReport:
    n_records: int
    first_record: DrawRecord
    last_record: DrawRecord
    period_gaps: dict[int, int]
    draws_per_day: list[tuple[str, str, int, float, float, int, int]]
    # Frekuensi digit
    global_digit_counts: list[int]
    global_chi2: float
    global_p: float
    digit_ci_stats: list[dict[str, float]]
    pos_digit_counts: list[list[int]]
    pos_chi2_p: list[tuple[float, float]]
    homogeneity_chi2: float
    homogeneity_df: int
    homogeneity_p: float
    sum_digits_mean: float
    # Duplikat & kedekatan Hamming
    exact_duplicates: list[tuple[str, list[int]]]
    duplicate_pairs: int
    expected_duplicate_pairs: float
    birthday_prob_any_repeat: float
    hamming_le1_pairs: int
    expected_hamming_le1: float
    # Pola struktural
    structural_patterns: list[PatternStat]
    monte_carlo_control: dict[str, dict[str, float]]
    # Bigram & 2D
    bigram_chi2: float
    bigram_p: float
    top_bigrams: list[tuple[str, int]]
    bottom_bigrams: list[tuple[str, int]]
    two_d_stats: dict[str, dict[str, object]]
    # Sekuensial / waktu / deterministik
    mi_permutation_sig: dict[int, list[tuple[str, float, float]]]
    mi_scan_total_tests: int
    mi_scan_bh_sig: list[dict[str, object]]
    mi_lag1_debiased_bits: list[dict[str, float | str]]
    within_draw_mi: list[tuple[str, float, float]]
    lcg_candidates: list[tuple[int, int, int]]
    best_linear_digit_rules: list[tuple[float, int, int, str]]
    # Upgrade Edisi 2.0
    digit_sum_test: dict[str, object]
    pattern_multiset_test: dict[str, object]
    odd_even_test: dict[str, object]
    big_small_test: dict[str, object]
    runs_ljung_box_pos: list[dict[str, object]]
    lag1_transition_mc: dict[str, object]
    power_analysis: dict[str, object]
    bayes_factor: dict[str, object]
    modulo_bias_check: dict[str, object]
    multiple_testing_table: list[MultipleTestEntry]
    multiplicity_ledger: list[dict[str, object]]
    inference_methods: dict[str, str]
    # Kesimpulan
    verdict_is_uniform: bool
    verdict_is_deterministic: bool
    verdict_summary: list[str]


def _search_lcg_mod_10000(int_vals: list[int]) -> list[tuple[int, int, int]]:
    """Cari kandidat LCG eksak X_{t+1} = (a * X_t + c) mod 10000 dengan >= 4 hit."""
    n = len(int_vals)
    seen: set[tuple[int, int]] = set()
    found: list[tuple[int, int, int]] = []
    for i in range(n - 3):
        x0, x1, x2, x3 = int_vals[i], int_vals[i + 1], int_vals[i + 2], int_vals[i + 3]
        dx = (x1 - x0) % 10000
        dy = (x2 - x1) % 10000
        if dx == 0:
            continue
        g = math.gcd(dx, 10000)
        if dy % g != 0:
            continue
        m_red = 10000 // g
        a0 = ((dy // g) * pow(dx // g, -1, m_red)) % m_red
        for k in range(g):
            a = a0 + k * m_red
            c = (x1 - a * x0) % 10000
            if (a, c) in seen:
                continue
            if (a * x2 + c) % 10000 == x3:
                seen.add((a, c))
                hits = sum(1 for t in range(n - 1) if (a * int_vals[t] + c) % 10000 == int_vals[t + 1])
                if hits >= 4:
                    found.append((a, c, hits))
    found.sort(key=lambda x: -x[2])
    return found


def _search_linear_digit_rules(records: list[DrawRecord]) -> list[tuple[float, int, int, str]]:
    """Cari aturan modular linier tunggal d[t][dst] = (a*d[t-lag][src] + k) mod 10 terbaik."""
    n = len(records)
    rules: list[tuple[float, int, int, str]] = []
    for dst in range(4):
        for lag in (1, 2):
            denom = n - lag
            if denom <= 0:
                continue
            for src in range(4):
                for a in range(1, 10):
                    for k in range(10):
                        hits = sum(
                            1
                            for t in range(lag, n)
                            if (a * records[t - lag].digits[src] + k) % 10 == records[t].digits[dst]
                        )
                        rate = hits / denom
                        if rate >= 0.19:
                            rules.append(
                                (rate, hits, denom, f"P{dst + 1}[t] = ({a}*P{src + 1}[t-{lag}] + {k}) mod 10")
                            )
    rules.sort(reverse=True)
    return rules[:5]


def _pattern_multiset_cat(digits: tuple[int, int, int, int]) -> int:
    s = tuple(sorted(Counter(digits).values(), reverse=True))
    if s == (1, 1, 1, 1):
        return 0
    if s == (2, 1, 1):
        return 1
    if s == (2, 2):
        return 2
    return 3  # 3-sama + 4-sama (digabung agar E >= 5 pada n >= 135)


def run_randomness_analysis(
    records: list[DrawRecord],
    mc_runs: int = 400,
    perm_runs: int = 400,
    seed: int = 42,
) -> RandomnessReport:
    """Jalankan seluruh suite uji keacakan Edisi 2.0, multiple-testing, daya, Bayes factor, dan stasioneritas."""
    n = len(records)
    if n < 5:
        raise ValueError("Minimal 5 record diperlukan untuk analisis statistik.")
    if mc_runs <= 0 or perm_runs <= 0:
        raise ValueError("mc_runs dan perm_runs harus positif agar inferensi Monte Carlo valid.")

    rng = random.Random(seed)
    inference_methods: dict[str, str] = {}
    gof_counter = 0

    def gof(observed: list[int], probabilities: list[float], label: str) -> tuple[float, float, float]:
        nonlocal gof_counter
        gof_counter += 1
        result = chi2_gof_auto(observed, probabilities, mc_runs=mc_runs, seed=seed + gof_counter * 1009)
        inference_methods[label] = str(result["method"])
        return float(result["statistic"]), float(result["p_value"]), float(result["mc_se"])

    period_gaps = dict(Counter(records[i].periode - records[i - 1].periode for i in range(1, n)))

    # 1. Stasioneritas per hari
    day_groups: dict[tuple[str, str], list[DrawRecord]] = defaultdict(list)
    for r in records:
        day_groups[(r.tanggal, r.hari)].append(r)
    draws_per_day = []
    for (tgl, hari), rs in day_groups.items():
        ds = [d for r in rs for d in r.digits]
        share_012 = sum(1 for d in ds if d in (0, 1, 2)) / len(ds)
        share_345 = sum(1 for d in ds if d in (3, 4, 5)) / len(ds)
        p01_cnt = sum(1 for r in rs if r.digits[0] == r.digits[1])
        abab_cnt = sum(1 for r in rs if r.digits[0] == r.digits[2] and r.digits[1] == r.digits[3])
        draws_per_day.append((tgl, hari, len(rs), share_012, share_345, p01_cnt, abab_cnt))

    # 2. Frekuensi digit global, Wilson 95% CI, z-score, & Beta credible interval
    all_digits = [d for r in records for d in r.digits]
    tot_digits = len(all_digits)
    c_global = Counter(all_digits)
    global_counts = [c_global[d] for d in range(10)]
    global_chi2, global_p, _ = gof(global_counts, [0.1] * 10, "Global digit/gabungan")

    raw_digit_ps = []
    digit_ci_stats: list[dict[str, float]] = []
    sd_digit = math.sqrt(tot_digits * 0.1 * 0.9)
    for d in range(10):
        cnt = global_counts[d]
        p_hat = cnt / tot_digits
        z_val = (cnt - tot_digits * 0.1) / sd_digit if sd_digit > 0 else 0.0
        pv = normal_two_sided_p(z_val)
        raw_digit_ps.append(pv)
        w_lo, w_hi = wilson_interval(cnt, tot_digits, Z_95)
        b_lo, b_hi = beta_credible_interval(1.0 + cnt, 9.0 + tot_digits - cnt, 0.95)
        digit_ci_stats.append(
            {
                "digit": float(d),
                "count": float(cnt),
                "expected": round(tot_digits * 0.1, 1),
                "prop": round(p_hat, 5),
                "z": round(z_val, 3),
                "p_raw": pv,
                "wilson_lo": round(w_lo, 5),
                "wilson_hi": round(w_hi, 5),
                "beta_mean": round((1.0 + cnt) / (10.0 + tot_digits), 5),
                "beta_lo": round(b_lo, 5),
                "beta_hi": round(b_hi, 5),
            }
        )
    digit_bonf = bonferroni_adjust(raw_digit_ps)
    digit_bh = bh_adjust(raw_digit_ps)
    for d in range(10):
        digit_ci_stats[d]["p_bonf"] = digit_bonf[d]
        digit_ci_stats[d]["p_bh"] = digit_bh[d]

    pos_counts: list[list[int]] = []
    pos_chi2_p: list[tuple[float, float]] = []
    for pos in range(4):
        cp = Counter(r.digits[pos] for r in records)
        arr = [cp[d] for d in range(10)]
        c2, pv, _ = gof(arr, [0.1] * 10, f"Digit posisi {pos + 1}")
        pos_counts.append(arr)
        pos_chi2_p.append((c2, pv))

    if n >= 50:
        hom_chi2, hom_df, hom_p = chi2_contingency(pos_counts)
        inference_methods["Homogenitas posisi"] = "asymptotic"
    else:
        hom_chi2, hom_df, _ = chi2_contingency(pos_counts)
        exceed = 0
        for _ in range(mc_runs):
            simulated = [[0] * 10 for _ in range(4)]
            for pos in range(4):
                for digit in rng.choices(range(10), k=n):
                    simulated[pos][digit] += 1
            sim_stat, _, _ = chi2_contingency(simulated)
            if sim_stat >= hom_chi2 - 1e-12:
                exceed += 1
        hom_p = (exceed + 1) / (mc_runs + 1)
        inference_methods["Homogenitas posisi"] = "monte_carlo"

    # Nilai int dipakai hanya sebagai kode string untuk pencarian LCG
    # eksploratif, bukan sebagai besaran kontinu yang dirata-rata/dikorelasi.
    int_vals = [r.val for r in records]
    sum_digits_mean = sum(sum(r.digits) for r in records) / n

    # 4. Duplikat eksak, Paradoks Ulang Tahun & Hamming <= 1
    by_res: dict[str, list[int]] = defaultdict(list)
    for r in records:
        by_res[r.result].append(r.periode)
    exact_dups = sorted([(k, ps) for k, ps in by_res.items() if len(ps) > 1], key=lambda x: (-len(x[1]), x[0]))
    dup_pairs = sum(len(ps) * (len(ps) - 1) // 2 for ps in by_res.values())
    exp_dup_pairs = n * (n - 1) / 2.0 / 10000.0
    bday_prob = birthday_repeat_prob(n, 10000)

    hamming_le1 = 0
    for i in range(n):
        di = records[i].digits
        for j in range(i + 1, n):
            dj = records[j].digits
            if sum(1 for p in range(4) if di[p] == dj[p]) >= 3:
                hamming_le1 += 1
    exp_hamming_le1 = n * (n - 1) / 2.0 * 37.0 / 10000.0

    # 5. Pola struktural (uji Binomial eksak)
    pattern_defs = [
        ("2D depan == 2D belakang (ABAB/AAAA)", lambda d: d[0] == d[2] and d[1] == d[3], 100 / 10000),
        ("ABAB murni (A != B)", lambda d: d[0] == d[2] and d[1] == d[3] and d[0] != d[1], 90 / 10000),
        ("AAAA (4 digit kembar)", lambda d: len(set(d)) == 1, 10 / 10000),
        ("AABB (kembar depan-belakang, A != B)", lambda d: d[0] == d[1] and d[2] == d[3] and d[0] != d[2], 90 / 10000),
        ("ABBA (palindrom, A != B)", lambda d: d[0] == d[3] and d[1] == d[2] and d[0] != d[1], 90 / 10000),
        ("AS == KOP (P1 == P2)", lambda d: d[0] == d[1], 0.1),
        ("KOP == KEPALA (P2 == P3)", lambda d: d[1] == d[2], 0.1),
        ("KEPALA == EKOR (P3 == P4)", lambda d: d[2] == d[3], 0.1),
        ("Ada twin bersebelahan", lambda d: d[0] == d[1] or d[1] == d[2] or d[2] == d[3], 1.0 - 7290 / 10000),
        ("4 digit beda semua (ABCD)", lambda d: len(set(d)) == 4, 5040 / 10000),
    ]
    structural_patterns: list[PatternStat] = []
    obs_abab = 0
    obs_p01 = 0
    for name, fn, prob in pattern_defs:
        matched = [r.result for r in records if fn(r.digits)]
        obs = len(matched)
        if name.startswith("2D depan =="):
            obs_abab = obs
        elif name.startswith("AS == KOP"):
            obs_p01 = obs
        exp = n * prob
        # Default pra-registrasi: dua sisi. OVER/UNDER tetap deskriptif,
        # bukan izin memilih ekor yang menguntungkan setelah melihat data.
        pv = binom_two_sided_p(obs, n, prob)
        direction = "OVER" if obs >= exp else "UNDER"
        structural_patterns.append(
            PatternStat(
                name=name,
                observed=obs,
                expected=exp,
                ratio=(obs / exp) if exp > 0 else 0.0,
                p_value=pv,
                direction=direction,
                examples=matched[:12],
            )
        )

    # 6. Kontrol Monte Carlo (menguji pola SETELAH mengontrol bias digit per posisi)
    pos_pools = [[r.digits[p] for r in records] for p in range(4)]
    obs_aabb = sum(
        1 for r in records if r.digits[0] == r.digits[1] and r.digits[2] == r.digits[3] and r.digits[0] != r.digits[2]
    )
    mc_abab, mc_p01, mc_aabb, mc_dups = [], [], [], []
    for _ in range(mc_runs):
        sim = [tuple(rng.choice(pos_pools[p]) for p in range(4)) for _ in range(n)]
        cs = Counter(sim)
        mc_dups.append(sum(v * (v - 1) // 2 for v in cs.values()))
        mc_abab.append(sum(1 for d in sim if d[0] == d[2] and d[1] == d[3]))
        mc_p01.append(sum(1 for d in sim if d[0] == d[1]))
        mc_aabb.append(sum(1 for d in sim if d[0] == d[1] and d[2] == d[3] and d[0] != d[2]))

    monte_carlo_control = {
        "ABAB/AAAA": {
            "observed": float(obs_abab),
            "emp_indep_mean": sum(mc_abab) / mc_runs,
            "p_value": (sum(1 for x in mc_abab if x >= obs_abab) + 1) / (mc_runs + 1),
        },
        "AS == KOP": {
            "observed": float(obs_p01),
            "emp_indep_mean": sum(mc_p01) / mc_runs,
            "p_value": (sum(1 for x in mc_p01 if x >= obs_p01) + 1) / (mc_runs + 1),
        },
        "AABB": {
            "observed": float(obs_aabb),
            "emp_indep_mean": sum(mc_aabb) / mc_runs,
            "p_value": (sum(1 for x in mc_aabb if x >= obs_aabb) + 1) / (mc_runs + 1),
        },
        "Duplikat 4D": {
            "observed": float(dup_pairs),
            "emp_indep_mean": sum(mc_dups) / mc_runs,
            "p_value": (sum(1 for x in mc_dups if x >= dup_pairs) + 1) / (mc_runs + 1),
        },
    }

    # 7. Uji Edisi 2.0: Jumlah Digit (6 kelas eksak), Pola Multiset (4 kelas), Ganjil/Genap, Besar/Kecil
    sum_probs = exact_digit_sum_probs(4)
    sum_bin_defs = [(0, 9), (10, 13), (14, 17), (18, 21), (22, 25), (26, 36)]
    sum_obs = [sum(1 for r in records if a <= sum(r.digits) <= b) for a, b in sum_bin_defs]
    sum_exp = [n * sum(sum_probs[s] for s in range(a, b + 1)) for a, b in sum_bin_defs]
    sum_chi2, sum_p, _ = gof(sum_obs, [sum(sum_probs[s] for s in range(a, b + 1)) for a, b in sum_bin_defs], "Jumlah digit")
    sum_df = len(sum_bin_defs) - 1
    digit_sum_test = {
        "bins": [
            {
                "label": f"{a}–{b}",
                "observed": o,
                "expected": round(e, 2),
                "contrib": round(((o - e) ** 2) / e, 3) if e > 0 else 0.0,
            }
            for (a, b), o, e in zip(sum_bin_defs, sum_obs, sum_exp)
        ],
        "chi2": round(sum_chi2, 2),
        "df": sum_df,
        "p_value": sum_p,
        "mean_obs": round(sum_digits_mean, 2),
        "mean_theory": 18.0,
        "sd_theory": round(math.sqrt(4 * 8.25), 2),
    }

    pat_labels = ["ABCD (Semua Beda)", "1-PAIR (Sepasang)", "2-PAIR (Dua Pasang)", "3/4-SAMA"]
    pat_probs = [0.504, 0.432, 0.027, 0.037]
    pat_obs = [sum(1 for r in records if _pattern_multiset_cat(r.digits) == k) for k in range(4)]
    pat_exp = [n * pr for pr in pat_probs]
    pat_chi2, pat_p, _ = gof(pat_obs, pat_probs, "Pola multiset")
    pat_df = len(pat_probs) - 1
    pattern_multiset_test = {
        "categories": [
            {"label": lbl, "observed": o, "expected": round(e, 2), "theory_pct": pr}
            for lbl, o, e, pr in zip(pat_labels, pat_obs, pat_exp, pat_probs)
        ],
        "chi2": round(pat_chi2, 2),
        "df": pat_df,
        "p_value": pat_p,
    }

    bin_probs = [math.comb(4, k) / 16.0 for k in range(5)]
    odd_obs = [sum(1 for r in records if sum(d % 2 for d in r.digits) == k) for k in range(5)]
    odd_exp = [n * pr for pr in bin_probs]
    odd_chi2, odd_p, _ = gof(odd_obs, bin_probs, "Ganjil/genap")
    odd_df = len(bin_probs) - 1
    odd_even_test = {
        "categories": [{"k": k, "observed": o, "expected": round(e, 2)} for k, (o, e) in enumerate(zip(odd_obs, odd_exp))],
        "chi2": round(odd_chi2, 2),
        "df": odd_df,
        "p_value": odd_p,
    }

    big_obs = [sum(1 for r in records if sum(d >= 5 for d in r.digits) == k) for k in range(5)]
    big_exp = [n * pr for pr in bin_probs]
    big_chi2, big_p, _ = gof(big_obs, bin_probs, "Besar/kecil")
    big_df = len(bin_probs) - 1
    big_small_test = {
        "categories": [{"k": k, "observed": o, "expected": round(e, 2)} for k, (o, e) in enumerate(zip(big_obs, big_exp))],
        "chi2": round(big_chi2, 2),
        "df": big_df,
        "p_value": big_p,
    }

    # 8. Runs test & Ljung–Box Q atas indikator biner (nominal-invarian!) per posisi
    runs_ljung_box_pos: list[dict[str, object]] = []
    for pos, name in enumerate(POSITION_NAMES):
        bits_big = [1 if r.digits[pos] >= 5 else 0 for r in records]
        bits_odd = [r.digits[pos] % 2 for r in records]
        r_big, mu_big, _, z_big, p_big_r = runs_test_binary(bits_big)
        r_odd, mu_odd, _, z_odd, p_odd_r = runs_test_binary(bits_odd)
        q_big, h_big, p_big_lb, acf_big = ljung_box_test([float(b) for b in bits_big], max_lag=20)
        q_odd, h_odd, p_odd_lb, _ = ljung_box_test([float(b) for b in bits_odd], max_lag=20)
        big_estimable = 0 < sum(bits_big) < n
        odd_estimable = 0 < sum(bits_odd) < n
        lb_big_estimable = big_estimable and h_big > 0 and any(b != bits_big[0] for b in bits_big)
        lb_odd_estimable = odd_estimable and h_odd > 0 and any(b != bits_odd[0] for b in bits_odd)
        runs_ljung_box_pos.append(
            {
                "position": name,
                "runs_big": {"runs": r_big, "expected": round(mu_big, 1), "z": round(z_big, 2), "p_value": p_big_r, "estimable": big_estimable},
                "runs_odd": {"runs": r_odd, "expected": round(mu_odd, 1), "z": round(z_odd, 2), "p_value": p_odd_r, "estimable": odd_estimable},
                "lb_big": {"q": round(q_big, 2), "df": h_big if lb_big_estimable else 0, "p_value": p_big_lb, "acf": [round(x, 3) for x in acf_big], "estimable": lb_big_estimable},
                "lb_odd": {"q": round(q_odd, 2), "df": h_odd if lb_odd_estimable else 0, "p_value": p_odd_lb, "estimable": lb_odd_estimable},
            }
        )

    # 9. Uji transisi 10x10 lag-1 pada EKOR (P4) dengan p-value permutasi Monte Carlo (Bab 6.4(c))
    ekor_seq = [r.digits[3] for r in records]
    trans_table = [[0] * 10 for _ in range(10)]
    for i in range(1, n):
        trans_table[ekor_seq[i - 1]][ekor_seq[i]] += 1
    trans_chi2, trans_df, trans_p_asym = chi2_contingency(trans_table)
    shuf_ekor = list(ekor_seq)
    ge_trans = 0
    mc_trans_runs = min(mc_runs, 1000)
    for _ in range(mc_trans_runs):
        rng.shuffle(shuf_ekor)
        t_sim = [[0] * 10 for _ in range(10)]
        for i in range(1, n):
            t_sim[shuf_ekor[i - 1]][shuf_ekor[i]] += 1
        c2_sim, _, _ = chi2_contingency(t_sim)
        if c2_sim >= trans_chi2 - 1e-12:
            ge_trans += 1
    trans_p_mc = (ge_trans + 1) / (mc_trans_runs + 1)
    lag1_transition_mc = {
        "position": "EKOR (P4)",
        "chi2": round(trans_chi2, 2),
        "df": trans_df,
        "p_asymptotic": trans_p_asym,
        "p_monte_carlo": trans_p_mc,
        "mc_runs": mc_trans_runs,
        "avg_expected_cell": round((n - 1) / 100.0, 2),
    }

    # 10. Bigram digit bersebelahan & 2D Head/Mid/Tail
    bigrams: list[str] = []
    for r in records:
        s = r.result
        bigrams.extend([s[0:2], s[1:3], s[2:4]])
    c_bg = Counter(bigrams)
    bg_obs = [c_bg[f"{i:02d}"] for i in range(100)]
    bg_chi2, bg_p = 0.0, 1.0
    if 3 * n / 100 >= 5:
        bg_chi2, _, bg_p = chi2_goodness_of_fit(bg_obs)
        inference_methods["Bigram bersebelahan"] = "asymptotic"
    else:
        bg_chi2, _, _ = chi2_goodness_of_fit(bg_obs)
        exceed = 0
        for _ in range(mc_runs):
            sim_pairs: list[str] = []
            for _ in range(n):
                digits = rng.choices(range(10), k=4)
                sim_pairs.extend((f"{digits[0]}{digits[1]}", f"{digits[1]}{digits[2]}", f"{digits[2]}{digits[3]}"))
            sim_counts = Counter(sim_pairs)
            sim_stat, _, _ = chi2_goodness_of_fit([sim_counts[f"{i:02d}"] for i in range(100)])
            if sim_stat >= bg_chi2 - 1e-12:
                exceed += 1
        bg_p = (exceed + 1) / (mc_runs + 1)
        inference_methods["Bigram bersebelahan"] = "monte_carlo"
    top_bigrams = c_bg.most_common(12)
    bottom_bigrams = sorted([(f"{i:02d}", c_bg[f"{i:02d}"]) for i in range(100)], key=lambda x: (x[1], x[0]))[:10]

    two_d_stats: dict[str, dict[str, object]] = {}
    for lbl, seq in (
        ("Head 2D (AS-KOP)", [r.head_2d for r in records]),
        ("Mid 2D (KOP-KEPALA)", [r.mid_2d for r in records]),
        ("Tail 2D (KEPALA-EKOR)", [r.tail_2d for r in records]),
    ):
        c2d = Counter(seq)
        obs_arr = [c2d[f"{i:02d}"] for i in range(100)]
        c2, pv, _ = gof(obs_arr, [0.01] * 100, f"Distribusi {lbl}")
        two_d_stats[lbl] = {
            "unique": len(c2d),
            "expected_unique": 100.0 * (1.0 - (0.99 ** n)),
            "chi2": c2,
            "p_value": pv,
            "top": c2d.most_common(8),
        }

    # 11. MI Permutation + Koreksi BH + Debiased MI pada indikator kategorik.
    mi_perm_sig: dict[int, list[tuple[str, float, float]]] = {}
    all_mi_entries: list[dict[str, object]] = []
    mi_lag1_debiased_bits: list[dict[str, float | str]] = []

    for lag in (1, 2, 3, 4, 24):
        if n - lag < 20:
            continue
        sig_pairs: list[tuple[str, float, float]] = []
        bias_bits = mi_plugin_bias_bits(10, 10, n - lag)
        for sp in range(4):
            for dp in range(4):
                xs = [records[i - lag].digits[sp] for i in range(lag, n)]
                ys = [records[i].digits[dp] for i in range(lag, n)]
                obs_mi_bits = mutual_info_bits(xs, ys)
                ys_shuf = list(ys)
                ge = 0
                for _ in range(perm_runs):
                    rng.shuffle(ys_shuf)
                    if mutual_info_bits(xs, ys_shuf) >= obs_mi_bits - 1e-12:
                        ge += 1
                pval = (ge + 1) / (perm_runs + 1)
                pair_name = f"P{sp + 1}->P{dp + 1}"
                if lag == 1 and sp == dp:
                    mi_lag1_debiased_bits.append(
                        {
                            "pair": pair_name,
                            "raw_bits": round(obs_mi_bits, 4),
                            "plugin_bias_bits": round(bias_bits, 4),
                            "debiased_bits": round(max(0.0, obs_mi_bits - bias_bits), 4),
                            "p_raw": round(pval, 4),
                        }
                    )
                all_mi_entries.append(
                    {
                        "lag": lag,
                        "pair": pair_name,
                        "mi_bits": round(obs_mi_bits, 4),
                        "debiased_bits": round(max(0.0, obs_mi_bits - bias_bits), 4),
                        "p_raw": pval,
                    }
                )
                if pval < 0.05:
                    sig_pairs.append((pair_name, obs_mi_bits, pval))
        mi_perm_sig[lag] = sig_pairs

    mi_raw_ps = [float(e["p_raw"]) for e in all_mi_entries]  # type: ignore[arg-type]
    mi_bonf = bonferroni_adjust(mi_raw_ps)
    mi_bh = bh_adjust(mi_raw_ps)
    mi_scan_bh_sig: list[dict[str, object]] = []
    for entry, pb, pbh in zip(all_mi_entries, mi_bonf, mi_bh):
        entry["p_bonf"] = round(pb, 4)
        entry["p_bh"] = round(pbh, 4)
        if pbh < 0.05:
            mi_scan_bh_sig.append(entry)

    within_draw_mi: list[tuple[str, float, float]] = []
    for i in range(4):
        for j in range(i + 1, 4):
            xs = [r.digits[i] for r in records]
            ys = [r.digits[j] for r in records]
            obs_mi = mutual_info_bits(xs, ys)
            ys_shuf = list(ys)
            ge = 0
            for _ in range(perm_runs):
                rng.shuffle(ys_shuf)
                if mutual_info_bits(xs, ys_shuf) >= obs_mi - 1e-12:
                    ge += 1
            within_draw_mi.append((f"P{i + 1}<->P{j + 1}", obs_mi, (ge + 1) / (perm_runs + 1)))

    # 12. Analisis Daya Uji & Ukuran Efek Cohen's w (Bab 6.6)
    obs_probs_g = [c / tot_digits for c in global_counts]
    w_global = cohens_w(obs_probs_g, [0.1] * 10)
    mde_w_pos = minimum_detectable_w(n, df=9, target_power=0.80, alpha=0.05)
    mde_w_global = minimum_detectable_w(tot_digits, df=9, target_power=0.80, alpha=0.05)
    power_scenarios = []
    for p1 in (0.13, 0.12, 0.11):
        q1 = (1.0 - p1) / 9.0
        w_s = cohens_w([p1] + [q1] * 9, [0.1] * 10)
        power_scenarios.append(
            {
                "p1": p1,
                "w": round(w_s, 4),
                "power_pos_at_n": round(chi2_power(w_s, n, df=9, alpha=0.05), 4),
                "power_global_at_4n": round(chi2_power(w_s, tot_digits, df=9, alpha=0.05), 4),
                "n_draws_needed_80pct_pos": sample_size_chi2_power(w_s, df=9, target_power=0.80, alpha=0.05),
                "n_digits_needed_prop_80pct": int(math.ceil(sample_size_two_sided_prop(0.10, p1, 0.05, 0.80))),
            }
        )
    power_analysis = {
        "cohens_w_global": round(w_global, 4),
        "mde_w_per_pos_80pct": round(mde_w_pos, 4),
        "mde_w_global_80pct": round(mde_w_global, 4),
        "scenarios": power_scenarios,
    }

    # 13. Bayes Factor Dirichlet–Multinomial BF01 / BF10 + Sensitivitas Prior (Bab 8.4)
    log10_bf10_1, bf01_1, bf10_1 = dirichlet_bayes_factor_01(global_counts, alpha0=1.0)
    sensitivity = []
    for a0 in (0.5, 1.0, 5.0, 10.0, 50.0):
        l10, _, _ = dirichlet_bayes_factor_01(global_counts, alpha0=a0)
        sensitivity.append({"alpha0": a0, "log10_bf10": round(l10, 3)})
    if log10_bf10_1 > 2.0:
        bf_interp = "Bukti SANGAT KUAT mendukung model bias (H1) vs acak seragam (H0)"
    elif log10_bf10_1 > 0.5:
        bf_interp = "Bukti moderat–kuat mendukung H1 (bias)"
    elif log10_bf10_1 < -0.5:
        bf_interp = "Bukti mendukung H0 (acak seragam)"
    else:
        bf_interp = "Tidak konklusif (mendekati netral)"
    bayes_factor = {
        "alpha0_default": 1.0,
        "log10_bf10": round(log10_bf10_1, 3),
        "bf01": bf01_1,
        "bf10": bf10_1,
        "interpretation": bf_interp,
        "sensitivity": sensitivity,
    }

    # 14. Diagnostik Modulo Bias 8-bit (Bab 7.4)
    cnt_0_5 = sum(global_counts[:6])
    cnt_6_9 = sum(global_counts[6:])
    pct_0_5 = cnt_0_5 / tot_digits
    ratio_05_vs_69 = (cnt_0_5 / 6.0) / (cnt_6_9 / 4.0) if cnt_6_9 > 0 else float("inf")
    c2_mod, _, p_mod = chi2_goodness_of_fit([cnt_0_5, cnt_6_9], [tot_digits * 6 / 10, tot_digits * 4 / 10])
    # Null mekanisme 8-bit lengkap: digits 0..5 masing-masing 26/256,
    # digits 6..9 masing-masing 25/256. Rasio saja tidak membuktikan kausasi.
    probs_8bit = [26.0 / 256.0] * 6 + [25.0 / 256.0] * 4
    expected_8bit_counts = [tot_digits * pr for pr in probs_8bit]
    c2_mod_8bit, _, p_mod_8bit = chi2_goodness_of_fit(global_counts, expected_8bit_counts)
    consistent_8bit = p_mod_8bit >= 0.01
    modulo_bias_check = {
        "cnt_0_5": cnt_0_5,
        "cnt_6_9": cnt_6_9,
        "pct_0_5": round(pct_0_5, 4),
        "expected_uniform_pct_0_5": 0.60,
        "expected_8bit_mod10_pct_0_5": round((6 * 26) / 256.0, 4),
        "expected_8bit_group_probabilities": [156.0 / 256.0, 100.0 / 256.0],
        "ratio_per_digit_05_vs_69": round(ratio_05_vs_69, 4),
        "expected_8bit_ratio": round(26.0 / 25.0, 4),
        "chi2_05_vs_69": round(c2_mod, 2),
        "p_value_05_vs_69": p_mod,
        "chi2_8bit_modulo": round(c2_mod_8bit, 3),
        "p_value_8bit_modulo": p_mod_8bit,
        "consistent_with_8bit_modulo": consistent_8bit,
        "explained_by_8bit_modulo": bool(global_p < 0.01 and consistent_8bit),
    }

    # 15. Tabel Koreksi Pengujian Berganda Kanonik (Bonferroni, Holm, BH q=0.05)
    raw_tests: list[tuple[str, str, str, float]] = [
        ("Digit gabungan (0–9)", "Distribusi", f"χ²={global_chi2:.2f}, df=9", global_p),
        ("Digit AS (P1)", "Distribusi", f"χ²={pos_chi2_p[0][0]:.2f}, df=9", pos_chi2_p[0][1]),
        ("Digit KOP (P2)", "Distribusi", f"χ²={pos_chi2_p[1][0]:.2f}, df=9", pos_chi2_p[1][1]),
        ("Digit KEPALA (P3)", "Distribusi", f"χ²={pos_chi2_p[2][0]:.2f}, df=9", pos_chi2_p[2][1]),
        ("Digit EKOR (P4)", "Distribusi", f"χ²={pos_chi2_p[3][0]:.2f}, df=9", pos_chi2_p[3][1]),
        ("Homogenitas 4 posisi (4×10)", "Distribusi", f"χ²={hom_chi2:.2f}, df={hom_df}", hom_p),
        ("Jumlah digit (6 kelas eksak)", "Pola 4D", f"χ²={sum_chi2:.2f}, df={sum_df}", sum_p),
        ("Pola multiset (Tabel 3.3)", "Pola 4D", f"χ²={pat_chi2:.2f}, df={pat_df}", pat_p),
        ("Banyak digit ganjil (5 kelas)", "Pola 4D", f"χ²={odd_chi2:.2f}, df={odd_df}", odd_p),
        ("Banyak digit besar ≥5 (5 kelas)", "Pola 4D", f"χ²={big_chi2:.2f}, df={big_df}", big_p),
        ("ABAB/AAAA (Binomial eksak)", "Struktural", f"obs={obs_abab}/{n}", structural_patterns[0].p_value),
        ("AS == KOP (Binomial eksak)", "Struktural", f"obs={obs_p01}/{n}", structural_patterns[5].p_value),
        ("Bigram bersebelahan (100 sel)", "Struktural", f"χ²={bg_chi2:.2f}, df=99", bg_p),
        (
            "Transisi Lag-1 EKOR (MC)",
            "Sekuensial",
            f"χ²={trans_chi2:.1f}, MC={mc_trans_runs}",
            trans_p_mc,
        ),
        (
            "Runs Besar/Kecil EKOR",
            "Sekuensial",
            f"z={runs_ljung_box_pos[3]['runs_big']['z']:+.2f}",  # type: ignore[index]
            float(runs_ljung_box_pos[3]["runs_big"]["p_value"]),  # type: ignore[index,arg-type]
        ),
        (
            "Ljung–Box Ganjil/Genap EKOR",
            "Sekuensial",
            f"Q={runs_ljung_box_pos[3]['lb_odd']['q']:.1f}, H={runs_ljung_box_pos[3]['lb_odd']['df']}",  # type: ignore[index]
            float(runs_ljung_box_pos[3]["lb_odd"]["p_value"]),  # type: ignore[index,arg-type]
        ),
    ]
    # Uji yang tak ter estimasi tidak boleh masuk sebagai p=1 bukti acak.
    if not bool(runs_ljung_box_pos[3]["runs_big"]["estimable"]):  # type: ignore[index]
        raw_tests = [entry for entry in raw_tests if entry[0] != "Runs Besar/Kecil EKOR"]
    if not bool(runs_ljung_box_pos[3]["lb_odd"]["estimable"]):  # type: ignore[index]
        raw_tests = [entry for entry in raw_tests if entry[0] != "Ljung–Box Ganjil/Genap EKOR"]
    ps_canon = [t[3] for t in raw_tests]
    bonf_c = bonferroni_adjust(ps_canon)
    holm_c = holm_adjust(ps_canon)
    bh_c = bh_adjust(ps_canon)
    multiple_testing_table: list[MultipleTestEntry] = []
    for (nm, cat, stat_s, pr), pb, ph, pbh in zip(raw_tests, bonf_c, holm_c, bh_c):
        multiple_testing_table.append(
            MultipleTestEntry(
                name=nm,
                category=cat,
                statistic=stat_s,
                p_raw=pr,
                p_bonferroni=pb,
                p_holm=ph,
                p_bh=pbh,
                rejected_bh=(pbh < 0.05),
                rejected_bonf=(pb < 0.05),
            )
        )
    multiple_testing_table.sort(key=lambda e: e.p_raw)

    # Seluruh hipotesis yang benar-benar diuji membentuk family terpisah.
    # `multiple_testing_table` 16 baris dipertahankan sebagai kompatibilitas
    # laporan lama; verdict berikut memakai multiplicity_ledger lengkap.
    full_tests = list(raw_tests)
    for idx, stat in enumerate(structural_patterns):
        if idx not in (0, 5):
            full_tests.append((f"Binomial: {stat.name}", "Struktural", f"obs={stat.observed}/{n}", stat.p_value))
    for lbl, info in two_d_stats.items():
        full_tests.append((f"Distribusi {lbl}", "2D", f"χ²={float(info['chi2']):.2f}, df=99", float(info["p_value"])))
    for row in runs_ljung_box_pos:
        pos_name = str(row["position"])
        for key, label in (("runs_big", "Runs Besar/Kecil"), ("runs_odd", "Runs Ganjil/Genap"), ("lb_big", "Ljung–Box Besar/Kecil"), ("lb_odd", "Ljung–Box Ganjil/Genap")):
            info = row[key]
            if (pos_name.startswith("EKOR") and label in ("Runs Besar/Kecil", "Ljung–Box Ganjil/Genap")) or not bool(info["estimable"]):  # type: ignore[index]
                continue
            full_tests.append((f"{label} {pos_name}", "Sekuensial", f"stat={float(info.get('z', info.get('q', 0.0))):.4f}", float(info["p_value"])))
    for entry in all_mi_entries:
        full_tests.append((f"MI lag-{entry['lag']} {entry['pair']}", "Informasi", f"MI={entry['mi_bits']} bit", float(entry["p_raw"])))
    for name, mi, pv in within_draw_mi:
        full_tests.append((f"MI dalam-draw {name}", "Informasi", f"MI={mi:.6f} bit", float(pv)))
    for name, info in monte_carlo_control.items():
        full_tests.append((f"Kontrol MC {name}", "Struktural", f"obs={info['observed']}", float(info["p_value"])))
    full_raw = [entry[3] for entry in full_tests]
    full_bonf = bonferroni_adjust(full_raw)
    full_holm = holm_adjust(full_raw)
    full_bh = bh_adjust(full_raw)
    multiplicity_ledger: list[dict[str, object]] = []
    for (nm, cat, stat_s, pr), pb, ph, pbh in zip(full_tests, full_bonf, full_holm, full_bh):
        multiplicity_ledger.append({
            "name": nm, "category": cat, "statistic": stat_s, "p_raw": pr,
            "p_bonferroni": pb, "p_holm": ph, "p_bh": pbh,
            "rejected_bh": pbh < 0.05, "rejected_bonf": pb < 0.05,
        })
    multiplicity_ledger.sort(key=lambda entry: float(entry["p_raw"]))

    # 16. Uji deterministik: LCG mod 10000 & aturan modular linier
    lcg_candidates = _search_lcg_mod_10000(int_vals)
    best_linear_rules = _search_linear_digit_rules(records)

    # Tidak menolak H0 bukan bukti keacakan. Boolean lama dipertahankan
    # sebagai status kompatibilitas, tetapi penjelasan selalu membawa daya/MDE.
    n_bh_rejected = sum(1 for entry in multiplicity_ledger if bool(entry["rejected_bh"]))
    is_uniform = n_bh_rejected == 0 and log10_bf10_1 <= 1.0
    exact_lcg = any(hits == n - 1 for _, _, hits in lcg_candidates)
    exact_linear = bool(best_linear_rules) and best_linear_rules[0][1] == best_linear_rules[0][2]
    is_deterministic = n >= 8 and (exact_lcg or exact_linear)

    summary: list[str] = []
    if not is_uniform:
        summary.append(
            f"DATA TIDAK KONSISTEN DENGAN NULL SERAGAM/INDEPENDEN ({n_bh_rejected}/{len(multiplicity_ledger)} "
            f"uji bertahan BH q=5%, Cohen's w={w_global:.3f}, log10(BF10)={log10_bf10_1:+.2f}). "
            "Ini menolak model nol yang diuji; bukan sertifikasi mekanisme atau rumus deterministik."
        )
    else:
        summary.append(
            f"Tidak ada uji yang bertahan koreksi BH q=5% pada n={n} periode "
            f"(efek minimum terdeteksi per posisi: w={mde_w_pos:.3f})."
        )

    top_digits = sorted(range(10), key=lambda d: -global_counts[d])
    summary.append(
        f"Bias Digit Dominan (uji homogenitas 4 posisi p={hom_p:.3f}): digit {top_digits[:3]} paling tinggi, "
        f"digit {top_digits[-3:]} paling rendah — dengan {len(mi_scan_bh_sig)}/{len(all_mi_entries)} "
        "pasangan MI lag bertahan koreksi BH (p-value mentah lag tertentu yang sempat <0.05 adalah positif palsu)."
    )

    if monte_carlo_control["ABAB/AAAA"]["p_value"] < 0.02 or monte_carlo_control["AS == KOP"]["p_value"] < 0.02:
        summary.append(
            "Anomali Pola Struktural (lolos kontrol Monte Carlo bias digit): "
            f"ABAB/AAAA={obs_abab}x (eksp. empiris {monte_carlo_control['ABAB/AAAA']['emp_indep_mean']:.2f}, "
            f"p={monte_carlo_control['ABAB/AAAA']['p_value']:.4f}) & "
            f"AS==KOP={obs_p01}x (eksp. empiris {monte_carlo_control['AS == KOP']['emp_indep_mean']:.2f}, "
            f"p={monte_carlo_control['AS == KOP']['p_value']:.4f})."
        )

    if not is_deterministic:
        summary.append(
            "Pencarian terbatas tidak menemukan kandidat aturan eksak dalam sampel. Ini bukan bukti "
            "bahwa proses nondeterministik. Kandidat LCG/linier bersifat eksploratif dan wajib "
            "dikonfirmasi pada data baru yang belum digunakan untuk pencarian."
        )
    else:
        summary.append("Terdeteksi kandidat pola deterministik kuat; perlu verifikasi konfirmatif pada periode baru.")

    return RandomnessReport(
        n_records=n,
        first_record=records[0],
        last_record=records[-1],
        period_gaps=period_gaps,
        draws_per_day=draws_per_day,
        global_digit_counts=global_counts,
        global_chi2=global_chi2,
        global_p=global_p,
        digit_ci_stats=digit_ci_stats,
        pos_digit_counts=pos_counts,
        pos_chi2_p=pos_chi2_p,
        homogeneity_chi2=hom_chi2,
        homogeneity_df=hom_df,
        homogeneity_p=hom_p,
        sum_digits_mean=sum_digits_mean,
        exact_duplicates=exact_dups,
        duplicate_pairs=dup_pairs,
        expected_duplicate_pairs=exp_dup_pairs,
        birthday_prob_any_repeat=bday_prob,
        hamming_le1_pairs=hamming_le1,
        expected_hamming_le1=exp_hamming_le1,
        structural_patterns=structural_patterns,
        monte_carlo_control=monte_carlo_control,
        bigram_chi2=bg_chi2,
        bigram_p=bg_p,
        top_bigrams=top_bigrams,
        bottom_bigrams=bottom_bigrams,
        two_d_stats=two_d_stats,
        mi_permutation_sig=mi_perm_sig,
        mi_scan_total_tests=len(all_mi_entries),
        mi_scan_bh_sig=mi_scan_bh_sig,
        mi_lag1_debiased_bits=mi_lag1_debiased_bits,
        within_draw_mi=within_draw_mi,
        lcg_candidates=lcg_candidates,
        best_linear_digit_rules=best_linear_rules,
        digit_sum_test=digit_sum_test,
        pattern_multiset_test=pattern_multiset_test,
        odd_even_test=odd_even_test,
        big_small_test=big_small_test,
        runs_ljung_box_pos=runs_ljung_box_pos,
        lag1_transition_mc=lag1_transition_mc,
        power_analysis=power_analysis,
        bayes_factor=bayes_factor,
        modulo_bias_check=modulo_bias_check,
        multiple_testing_table=multiple_testing_table,
        multiplicity_ledger=multiplicity_ledger,
        inference_methods=inference_methods,
        verdict_is_uniform=is_uniform,
        verdict_is_deterministic=is_deterministic,
        verdict_summary=summary,
    )
